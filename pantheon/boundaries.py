"""Thought-unit boundary tracking and lexical backtrack / contradiction detection.

Tracks discrete structural units during generation (paragraphs, lines, sentences, steps,
code comments) so Pantheon can pin backend cache snapshots at meaningful thought starts
(`t0`) and label or confirm logical backtracks ("wait, no", "actually, that's wrong", etc.).
"""
from __future__ import annotations

import collections
import dataclasses
import re
from typing import Any

import torch


# Patterns indicating a logical backtrack / self-correction / revision in thinking or code comments.
BACKTRACK_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("wait_pivot", re.compile(r"(?:^|[\s.,;:(\-])wait(?:\s+a\s+(?:sec(?:ond)?|minute|moment))?[,!.:]?\s+(?:no|but|that|let|if|is|are|did|hold|actually|we|i\b)", re.IGNORECASE)),
    ("wait_comma", re.compile(r"(?:^|\n|[.!?]\s+)wait[,!]\s+", re.IGNORECASE)),
    ("hold_on", re.compile(r"\bhold\s+on\b", re.IGNORECASE)),
    ("actually_no", re.compile(r"\bactually[,\s]+(?:no|wait|that'?s|it'?s\s+not|we\s+need|let'?s|i\s+(?:made|missed|forgot|misread))", re.IGNORECASE)),
    ("no_wait", re.compile(r"(?:^|\n|[.!?]\s+)no[,!]\s+(?:wait|that|actually|it|let|we|i\b)", re.IGNORECASE)),
    ("wrong_realization", re.compile(r"\b(?:that'?s|this\s+is|that\s+is)\s+(?:not\s+right|wrong|incorrect|impossible|a\s+mistake)\b", re.IGNORECASE)),
    ("recheck", re.compile(r"\blet\s+(?:me|us)\s+(?:re-?check|re-?read|re-?think|recalculate|recompute|start\s+over|try\s+again|double[- ]check)\b", re.IGNORECASE)),
    ("mistake_word", re.compile(r"\b(?:oops|my\s+bad|i\s+made\s+a\s+mistake|i\s+misread|i\s+miscalculated|contradiction)\b", re.IGNORECASE)),
    ("doesnt_work", re.compile(r"\b(?:doesn'?t|does\s+not|won'?t|cannot|can'?t)\s+(?:work|match|make\s+sense|hold|satisfy)\b", re.IGNORECASE)),
    ("hmm_pivot", re.compile(r"\bhmm+[,.!?\s]+(?:no|wait|that|actually|but|why)\b", re.IGNORECASE)),
)

# Strict contradiction / error patterns for 2-stage rewind confirmation (excludes benign "let me test/check").
CONTRADICTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("wait_neg", re.compile(r"\bwait[,!.:]?\s+(?:no|but|that'?s\s+(?:not|wrong|incorrect)|this\s+is\s+(?:not|wrong)|actually|it'?s\s+not)\b", re.IGNORECASE)),
    ("actually_no", re.compile(r"\bactually[,\s]+(?:no|wait|that'?s|it'?s\s+not|we\s+need|i\s+(?:made|missed|forgot|misread))", re.IGNORECASE)),
    ("no_wait", re.compile(r"(?:^|\n|[.!?]\s+)no[,!]\s+(?:wait|that|actually|it)\b", re.IGNORECASE)),
    ("wrong_realization", re.compile(r"\b(?:that'?s|this\s+is|that\s+is)\s+(?:not\s+(?:quite\s+)?right|wrong|incorrect|impossible|a\s+mistake|backwards)\b", re.IGNORECASE)),
    ("mistake_word", re.compile(r"\b(?:oops|my\s+bad|i\s+made\s+a\s+mistake|i\s+misread|i\s+miscalculated|contradiction|bug)\b", re.IGNORECASE)),
    ("doesnt_work", re.compile(r"\b(?:doesn'?t|does\s+not|won'?t|cannot|can'?t)\s+(?:work|match|make\s+sense|hold|satisfy|handle)\b", re.IGNORECASE)),
    ("hold_on", re.compile(r"\bhold\s+on\b", re.IGNORECASE)),
)

# Empty meta-filler phrases that carry no substantive correction yet.
_META_FILLER_RE = re.compile(
    r"\b(?:wait|hold\s+on|actually|no|oops|hmm+|that'?s|this\s+is|that\s+is|"
    r"not\s+(?:quite\s+)?right(?:\s+either)?|wrong|incorrect|let\s+(?:me|us)|"
    r"i\s+need\s+to|i\s+should|think(?:\s+about\s+this)?|reconsider|re-?read|re-?check|"
    r"check\s+again|more\s+carefully|carefully|again|the\s+problem|the\s+question|"
    r"the\s+prompt|step\s+by\s+step|look\s+at|for\s+a\s+(?:second|moment|minute)|"
    r"a\s+bit|really|just|so|and|but|or|the|this|that|it|is|be|to|of|in|on|for|a|an)\b",
    re.IGNORECASE,
)


@dataclasses.dataclass
class BacktrackMatch:
    rule: str
    matched_text: str
    char_start: int
    char_end: int


@dataclasses.dataclass
class ThoughtCheckpoint:
    """A pinned thought-unit start boundary `t0` on the checkpoint stack."""

    unit_id: int
    gen_idx: int                               # number of generated tokens BEFORE this boundary
    abs_seq_len: int                           # backend KV/cache sequence length at this boundary
    snapshot: Any                              # opaque backend snapshot returned by `backend.snapshot()`
    hidden_anchor: torch.Tensor | None = None  # monitored hidden state h_{t0} for drift features
    text_prefix_tail: str = ""
    boundary_reason: str = "init"
    rewind_count: int = 0


def detect_lexical_backtrack(text: str, lookback_chars: int = 160) -> BacktrackMatch | None:
    """Scan the tail of generated text for a logical backtrack cue."""
    if not text:
        return None
    offset = max(0, len(text) - lookback_chars)
    window = text[offset:]
    for name, pat in BACKTRACK_PATTERNS:
        m = pat.search(window)
        if m is not None:
            return BacktrackMatch(
                rule=name,
                matched_text=m.group(0),
                char_start=offset + m.start(),
                char_end=offset + m.end(),
            )
    return None


def detect_strict_contradiction(text: str, lookback_chars: int = 200) -> BacktrackMatch | None:
    """Detect an explicit contradiction or error realization (excluding benign verification)."""
    if not text:
        return None
    offset = max(0, len(text) - lookback_chars)
    window = text[offset:]
    for name, pat in CONTRADICTION_PATTERNS:
        m = pat.search(window)
        if m is not None:
            return BacktrackMatch(
                rule=name,
                matched_text=m.group(0),
                char_start=offset + m.start(),
                char_end=offset + m.end(),
            )
    return None


def extract_content_terms(text: str) -> list[str]:
    """Extract normalized substantive content terms (identifiers, numbers, math symbols)."""
    if not text:
        return []
    cleaned = re.sub(r"```[a-zA-Z]*", " ", text)
    cleaned = _META_FILLER_RE.sub(" ", cleaned)
    return [
        t.lower()
        for t in re.findall(r"[A-Za-z_][A-Za-z0-9_]{1,}|-?\d+(?:\.\d+)?|[+\-*/=<>!%]+", cleaned)
    ]


def has_substantive_realization(realization_text: str, min_content_tokens: int = 4) -> bool:
    """Return True iff the clause after the contradiction cue has real content, not meta-filler."""
    m = detect_strict_contradiction(realization_text, lookback_chars=len(realization_text) + 16)
    if m is None:
        m = detect_lexical_backtrack(realization_text, lookback_chars=len(realization_text) + 16)
    tail = realization_text[m.char_end :] if m is not None else realization_text
    return len(extract_content_terms(tail)) >= min_content_tokens


def _find_all_pattern_matches(
    text: str,
    patterns: tuple[tuple[str, re.Pattern[str]], ...],
) -> list[BacktrackMatch]:
    raw: list[BacktrackMatch] = []
    for name, pat in patterns:
        for m in pat.finditer(text):
            raw.append(BacktrackMatch(rule=name, matched_text=m.group(0), char_start=m.start(), char_end=m.end()))
    raw.sort(key=lambda x: (x.char_start, -(x.char_end - x.char_start)))
    merged: list[BacktrackMatch] = []
    last_end = -1
    for m in raw:
        if m.char_start >= last_end:
            merged.append(m)
            last_end = m.char_end
    return merged


def find_all_lexical_backtracks(text: str) -> list[BacktrackMatch]:
    """Find all non-overlapping lexical backtrack cues in a full trace (for offline labeling)."""
    return _find_all_pattern_matches(text, BACKTRACK_PATTERNS)


def find_all_strict_contradictions(text: str) -> list[BacktrackMatch]:
    """Find all non-overlapping strict contradiction / error cues (excluding benign re-checks)."""
    return _find_all_pattern_matches(text, CONTRADICTION_PATTERNS)


def infer_rewind_depth(
    full_text: str,
    match: BacktrackMatch,
    tok_idx: int,
    piece_char_starts: list[int],
    checkpoints: list[tuple[int, str]],
    *,
    min_rewind_tokens: int = 12,
    max_depth: int = 2,
) -> int:
    """Infer target rewind depth `d in {0..max_depth}` for a contradiction event at `tok_idx`.

    Matches substantive terms in the post-contradiction realization back against the last
    `max_depth + 1` eligible thought units on the boundary stack, preferring the earliest
    unit that introduced the contradicted entity/number, with a paragraph-boundary fallback.
    """
    eligible = [(gi, br) for gi, br in checkpoints if (tok_idx - gi) >= min_rewind_tokens]
    if len(eligible) <= 1:
        return 0
    cand_k = min(max_depth + 1, len(eligible))
    n_pcs = len(piece_char_starts)

    def _tok_to_char(ti: int) -> int:
        if ti <= 0 or n_pcs == 0:
            return 0
        if ti >= n_pcs:
            return len(full_text)
        return piece_char_starts[ti]

    real_tail = full_text[match.char_end : min(len(full_text), match.char_end + 180)]
    real_terms = set(extract_content_terms(real_tail))

    overlaps: list[int] = []
    for d in range(cand_k):
        start_tok = eligible[-1 - d][0]
        end_tok = tok_idx if d == 0 else eligible[-d][0]
        seg = full_text[_tok_to_char(start_tok) : _tok_to_char(end_tok)]
        seg_terms = set(extract_content_terms(seg))
        overlaps.append(len(real_terms & seg_terms))

    max_ov = max(overlaps) if overlaps else 0
    if max_ov >= 2:
        for d in range(cand_k - 1, -1, -1):
            if overlaps[d] >= 2:
                return d
    elif max_ov == 1:
        for d in range(cand_k - 1, -1, -1):
            if overlaps[d] >= 1:
                return d

    # Structural fallback: nearest paragraph boundary among candidates, or step back if unit is tiny.
    for d in range(cand_k):
        if eligible[-1 - d][1] in ("paragraph", "prompt_end"):
            return d
    if (tok_idx - eligible[-1][0]) < 24 and cand_k >= 2:
        return 1
    return 0


def classify_boundary(prev_text: str, new_piece: str) -> str | None:
    """Return a boundary type if `new_piece` ends a discrete thought unit, else None."""
    if not new_piece:
        return None
    combined = (prev_text[-8:] if prev_text else "") + new_piece
    if "<think>" in new_piece:
        return "think_open"
    if "\n\n" in combined[-len(new_piece) - 2 :]:
        return "paragraph"
    if new_piece.endswith("\n") or "\n" in new_piece:
        return "newline"
    if re.search(r"(?<!\d)[.!?]\s+$", combined):
        return "sentence"
    if re.search(r"\n\s*(?:#|//|-\s|\d+\.\s)$", combined):
        return "unit_marker"
    return None


_PROSE_START_PREFIXES = (
    "Okay", "So ", "So,", "Wait", "Actually", "Let ", "Let'", "Now ", "Now,",
    "First", "Second", "Third", "Then", "Next", "Finally", "However", "But ",
    "Note ", "Note:", "Here ", "Here'", "The ", "This ", "That ", "These ",
    "If the ", "If we ", "If a ", "If it ", "If you ", "For example", "In Python",
    "We ", "I ", "Another ", "Testing", "Check ", "Checking", "Therefore", "Thus",
    "Yes", "No,", "No!", "Hmm", "Oops", "Hold ", "Maybe", "Alternatively",
)

_TOP_DECL_PREFIXES = (
    "def ", "async def ", "class ", "fn ", "pub fn ", "struct ", "impl ", "enum ",
    "function ", "async function ", "export function ", "int ", "void ", "double ",
    "float ", "bool ", "char ", "std::", "public ", "private ", "static ",
)

_CODE_OPENER_PREFIXES = _TOP_DECL_PREFIXES + (
    "import ", "from ", "for ", "while ", "if ", "elif ", "else:", "try:", "except",
    "finally:", "with ", "return", "assert ", "@", "#include", "const ", "let ", "var ",
    "SELECT ", "CREATE ",
)


class CodeBlockTracker:
    """Line-level code-block state machine (exact parity with C++ code_block_tracker).

    Tracks fenced (```) and unfenced indented/braced code blocks so BoundaryStack
    suppresses mid-code rewind targets and pins atomic code_entry / code_exit boundaries.
    """

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.in_fence: bool = False
        self.in_inline: bool = False
        self.brace_depth: int = 0
        self.cur_line: str = ""
        self.entered_code_on_piece: bool = False
        self.exited_code_on_piece: bool = False
        self.top_level_decl_on_piece: bool = False

    @property
    def in_code(self) -> bool:
        return self.in_fence or self.in_inline

    @staticmethod
    def _net_braces(s: str) -> int:
        d = 0
        in_sq = in_dq = esc = False
        for ch in s:
            if esc:
                esc = False
                continue
            if ch == "\\":
                esc = True
                continue
            if ch == "'" and not in_dq:
                in_sq = not in_sq
                continue
            if ch == '"' and not in_sq:
                in_dq = not in_dq
                continue
            if not in_sq and not in_dq:
                if ch == "{":
                    d += 1
                elif ch == "}":
                    d -= 1
        return d

    def _finish_line(self, raw: str) -> None:
        ind = 0
        for ch in raw:
            if ch == " ":
                ind += 1
            elif ch == "\t":
                ind += 4
            else:
                break
        t = raw.strip()
        if t.startswith("```"):
            if not self.in_fence:
                self.in_fence = True
                self.brace_depth = 0
                self.entered_code_on_piece = True
            else:
                self.in_fence = False
                self.in_inline = False
                self.brace_depth = 0
                self.exited_code_on_piece = True
            return
        if self.in_fence:
            if ind == 0 and self.brace_depth == 0 and t.startswith(_TOP_DECL_PREFIXES):
                self.top_level_decl_on_piece = True
            self.brace_depth = max(0, self.brace_depth + self._net_braces(t))
            return
        if not t:
            if self.in_inline and self.brace_depth == 0:
                self.in_inline = False
                self.exited_code_on_piece = True
            return
        prose = t.startswith(_PROSE_START_PREFIXES)
        decl = (not prose) and t.startswith(_TOP_DECL_PREFIXES)
        opener = (not prose) and t.startswith(_CODE_OPENER_PREFIXES)
        if self.in_inline:
            if ind == 0 and self.brace_depth == 0 and decl:
                self.top_level_decl_on_piece = True
                self.brace_depth = max(0, self.brace_depth + self._net_braces(t))
            elif (
                ind >= 2
                or opener
                or self.brace_depth > 0
                or t[0] in ("#", ")", "]", "}")
                or t.startswith("//")
            ):
                self.brace_depth = max(0, self.brace_depth + self._net_braces(t))
            else:
                self.in_inline = False
                self.brace_depth = 0
                self.exited_code_on_piece = True
        else:
            if decl or (
                not prose
                and t.startswith(("import ", "from ", "for ", "while ", "assert ", "#include"))
            ):
                self.in_inline = True
                self.entered_code_on_piece = True
                self.brace_depth = max(0, self._net_braces(t))

    def feed_piece(self, piece: str) -> None:
        self.entered_code_on_piece = False
        self.exited_code_on_piece = False
        self.top_level_decl_on_piece = False
        for ch in piece:
            if ch == "\n":
                self._finish_line(self.cur_line)
                self.cur_line = ""
            else:
                self.cur_line += ch
        if not self.in_fence and not self.in_inline and len(self.cur_line) >= 3:
            t = self.cur_line.strip()
            if t.startswith("```") or (not t.startswith(_PROSE_START_PREFIXES) and t.startswith(_TOP_DECL_PREFIXES)):
                self.entered_code_on_piece = True

    def rebuild(self, pieces: list[str]) -> None:
        self.reset()
        for p in pieces:
            self.feed_piece(p)


class BoundaryStack:
    """Bounded stack of thought-unit checkpoints supporting rewind and multi-level escalation."""

    def __init__(self, max_checkpoints: int = 16, min_unit_tokens: int = 6):
        self.max_checkpoints = max_checkpoints
        self.min_unit_tokens = min_unit_tokens
        self._stack: collections.deque[ThoughtCheckpoint] = collections.deque(maxlen=max_checkpoints)
        self._next_unit_id = 0

    def __len__(self) -> int:
        return len(self._stack)

    @property
    def latest(self) -> ThoughtCheckpoint | None:
        return self._stack[-1] if self._stack else None

    def all(self) -> list[ThoughtCheckpoint]:
        return list(self._stack)

    def can_push(self, gen_idx: int, force: bool = False) -> bool:
        if force or not self._stack:
            return True
        return (gen_idx - self._stack[-1].gen_idx) >= self.min_unit_tokens

    def push(
        self,
        gen_idx: int,
        abs_seq_len: int,
        snapshot: Any,
        hidden_anchor: torch.Tensor | None = None,
        text_prefix_tail: str = "",
        boundary_reason: str = "unit",
        force: bool = False,
    ) -> ThoughtCheckpoint | None:
        if not self.can_push(gen_idx, force=force):
            return None
        cp = ThoughtCheckpoint(
            unit_id=self._next_unit_id,
            gen_idx=gen_idx,
            abs_seq_len=abs_seq_len,
            snapshot=snapshot,
            hidden_anchor=hidden_anchor.detach().clone() if hidden_anchor is not None else None,
            text_prefix_tail=text_prefix_tail[-80:],
            boundary_reason=boundary_reason,
        )
        self._next_unit_id += 1
        self._stack.append(cp)
        return cp

    def select_rewind_target(
        self,
        current_gen_idx: int,
        min_rewind_tokens: int = 4,
        depth_back: int = 0,
        max_rewinds_per_unit: int = 2,
    ) -> ThoughtCheckpoint | None:
        """Pick a boundary `t0` to rewind to, escalating deeper if a boundary was already retried."""
        if not self._stack:
            return None
        eligible = [cp for cp in self._stack if (current_gen_idx - cp.gen_idx) >= min_rewind_tokens]
        if not eligible:
            return None
        idx = max(0, len(eligible) - 1 - depth_back)
        while idx > 0 and eligible[idx].rewind_count >= max_rewinds_per_unit:
            idx -= 1
        target = eligible[idx]
        if target.rewind_count >= max_rewinds_per_unit:
            return None
        return target

    def truncate_after(self, target_gen_idx: int) -> None:
        """Drop any checkpoints strictly after `target_gen_idx` following a rewind."""
        while self._stack and self._stack[-1].gen_idx > target_gen_idx:
            self._stack.pop()
