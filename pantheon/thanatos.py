"""Thanatos: inference-time tail k-mer doomloop detection and calibration.

Pure token-ID tail loop detector matching `llama_pantheon::detect_tail_doomloop`
in the Polaris `llama.cpp` fork, plus an offline threshold calibration sweep and
CLI for tuning `(kmer_len, window, min_kmer_repeats, sat_ratio)` on any new
backbone's tokenizer and baseline traces.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

DEFAULT_THANATOS_PHRASES: tuple[str, str, str] = (
    "\nWait — I'm going in circles. Let me drop this line of thought and approach the problem from a fresh angle:\n",
    "\nHold on, that angle looped too. Let me discard that attempt, re-read the problem carefully, and try a different method:\n",
    "\nLet me step back one last time, keep only what I have actually verified, and carefully finish the derivation:\n",
)


@dataclass(frozen=True)
class ThanatosConfig:
    """Calibrated Thanatos runtime parameters (matching `llama_pantheon_gen_config`)."""

    kmer_len: int = 16
    window: int = 4096
    min_kmer_repeats: int = 12
    min_span: int = 48
    sat_ratio: float = 0.30
    check_stride: int = 4
    max_escapes: int = 3
    escape_temp: float = 0.8
    escape_temp_tokens: int = 100
    min_think_after_escape: int = 48
    rollback_step: int = 0
    phrases: tuple[str, ...] = DEFAULT_THANATOS_PHRASES


@dataclass
class DoomloopMatch:
    """Result of `detect_tail_doomloop` (1:1 parity with C++ `doomloop_match`)."""

    detected: bool = False
    loop_start_idx: int = -1
    period: int = 0
    repeats: int = 0
    unique_ratio: float = 1.0
    reason: str = ""


def detect_tail_doomloop(
    gen_ids: Sequence[int],
    floor_idx: int = 0,
    kmer_len: int = 16,
    window: int = 4096,
    min_kmer_repeats: int = 12,
    min_span: int = 48,
    sat_ratio: float = 0.30,
) -> DoomloopMatch:
    """Detect a repetitive tail doomloop in generated token IDs.

    Exact Python mirror of `llama_pantheon::detect_tail_doomloop`:
      1. Exact periodic tail cycle (`p` in `[4, min(512, avail // 3)]`, `>= 3` copies).
      2. Repeated `k`-mer within trailing `window` whose last occurrence sits
         within `clamp(window // 4, 128, 512)` tokens of the current tail.
      3. Trailing unique `k`-mer saturation ratio (`unique / total < sat_ratio`)
         checked over trailing 256-token and 512-token windows to catch drifting
         or mutating loops.
    """
    res = DoomloopMatch()
    n = len(gen_ids)
    start_floor = max(0, min(floor_idx, n))
    avail = n - start_floor
    k = max(4, int(kmer_len))
    req_span = max(int(min_span), 2 * k)
    if avail < req_span:
        return res

    # 1. Exact periodic tail cycle check: P in [4, min(512, avail // 3)].
    max_p = min(512, avail // 3)
    for p in range(4, max_p + 1):
        match_len = 0
        while (n - 1 - match_len - p) >= start_floor and gen_ids[n - 1 - match_len] == gen_ids[n - 1 - match_len - p]:
            match_len += 1
        total_len = match_len + p
        copies = total_len // p
        if copies >= 3 and copies * p >= req_span:
            res.detected = True
            res.period = p
            res.repeats = copies
            res.loop_start_idx = n - copies * p
            res.unique_ratio = float(p) / float(copies * p)
            res.reason = "periodic"
            return res

    # 2. Trailing-window k-mer repeat count.
    win_start = max(start_floor, n - max(int(window), k * 4))
    n_kmers = (n - win_start) - k + 1
    if n_kmers < min_kmer_repeats:
        return res

    tail_proximity = max(128, min(512, int(window) // 4))
    best_count = 0
    best_first_pos = -1

    # kmer tuple -> [first_pos, last_pos, count]
    table: dict[tuple[int, ...], list[int]] = {}
    for pos in range(win_start, n - k + 1):
        key = tuple(gen_ids[pos : pos + k])
        st = table.get(key)
        if st is None:
            st = [pos, pos, 1]
            table[key] = st
        else:
            st[1] = pos
            st[2] += 1
        if (
            st[2] >= min_kmer_repeats
            and (st[1] + k - st[0]) >= req_span
            and (n - (st[1] + k)) <= tail_proximity
        ):
            if st[2] > best_count or (st[2] == best_count and (best_first_pos < 0 or st[0] < best_first_pos)):
                best_count = st[2]
                best_first_pos = st[0]

    if best_count >= min_kmer_repeats and best_first_pos >= 0:
        res.detected = True
        res.period = 0
        res.repeats = best_count
        res.loop_start_idx = best_first_pos
        res.reason = "kmer_repeat"
        return res

    # 2b. Tail unique k-mer saturation over trailing 256-tok and 512-tok windows.
    if 0.0 < sat_ratio < 1.0:
        for target_w in (256, 512):
            sat_win = min(avail, target_w)
            if sat_win < 160 or (target_w == 512 and avail < 384):
                continue
            sat_start = n - sat_win
            total_sat = sat_win - k + 1
            seen: dict[tuple[int, ...], int] = {}
            earliest_rp = -1
            for pos in range(sat_start, n - k + 1):
                key = tuple(gen_ids[pos : pos + k])
                prev_pos = seen.get(key)
                if prev_pos is not None:
                    if earliest_rp < 0 or prev_pos < earliest_rp:
                        earliest_rp = prev_pos
                else:
                    seen[key] = pos
            unique_sat = len(seen)
            u_ratio = float(unique_sat) / float(max(1, total_sat))
            if u_ratio < res.unique_ratio:
                res.unique_ratio = u_ratio
            if u_ratio < sat_ratio and earliest_rp >= 0:
                res.detected = True
                res.period = 0
                res.repeats = total_sat - unique_sat
                res.loop_start_idx = earliest_rp
                res.reason = "kmer_saturation"
                return res

    return res


def extract_think_text(text: str, close_tag: str = "</think>") -> tuple[str, bool]:
    """Return `(think_body, closed)` by isolating content before `</think>`."""
    idx = text.find(close_tag)
    if idx < 0:
        return text, False
    return text[:idx], True


@dataclass
class TraceScanResult:
    """Offline `<think>`-only replay outcome for a single trace."""

    triggered: bool = False
    trigger_tok: int = -1
    match: DoomloopMatch | None = None
    n_think_tokens: int = 0
    closed: bool = False


def scan_trace_tokens(
    think_token_ids: Sequence[int],
    cfg: ThanatosConfig | None = None,
    *,
    closed: bool = False,
) -> TraceScanResult:
    """Replay `detect_tail_doomloop` online every `cfg.check_stride` tokens."""
    c = cfg or ThanatosConfig()
    n = len(think_token_ids)
    stride = max(1, int(c.check_stride))
    min_pos = max(c.min_span, 2 * max(4, c.kmer_len))
    for end in range(min_pos, n + 1, stride):
        m = detect_tail_doomloop(
            think_token_ids[:end],
            floor_idx=0,
            kmer_len=c.kmer_len,
            window=c.window,
            min_kmer_repeats=c.min_kmer_repeats,
            min_span=c.min_span,
            sat_ratio=c.sat_ratio,
        )
        if m.detected:
            return TraceScanResult(
                triggered=True,
                trigger_tok=end,
                match=m,
                n_think_tokens=n,
                closed=closed,
            )
    if n >= min_pos and (n - min_pos) % stride != 0:
        m = detect_tail_doomloop(
            think_token_ids,
            floor_idx=0,
            kmer_len=c.kmer_len,
            window=c.window,
            min_kmer_repeats=c.min_kmer_repeats,
            min_span=c.min_span,
            sat_ratio=c.sat_ratio,
        )
        if m.detected:
            return TraceScanResult(
                triggered=True,
                trigger_tok=n,
                match=m,
                n_think_tokens=n,
                closed=closed,
            )
    return TraceScanResult(triggered=False, trigger_tok=-1, match=None, n_think_tokens=n, closed=closed)


@dataclass
class CalibrationPoint:
    """Summary metrics for one `(kmer_len, window, min_kmer_repeats, sat_ratio)` config."""

    kmer_len: int
    window: int
    min_kmer_repeats: int
    sat_ratio: float
    n_unclosed: int
    unclosed_hits: int
    unclosed_capture_pct: float
    n_closed: int
    closed_hits: int
    closed_trigger_pct: float
    median_closed_hit_len: int
    reasons: dict[str, int]


DEFAULT_CALIBRATION_GRID: tuple[tuple[int, int, int, float], ...] = (
    (12, 2048, 4, 0.45),
    (16, 2048, 6, 0.35),
    (16, 4096, 8, 0.35),
    (16, 4096, 10, 0.30),
    (16, 4096, 12, 0.30),
    (16, 4096, 16, 0.25),
    (20, 4096, 12, 0.30),
)


def sweep_thanatos_thresholds(
    tokenized_traces: Sequence[tuple[Sequence[int], bool]],
    grid: Iterable[tuple[int, int, int, float]] = DEFAULT_CALIBRATION_GRID,
    *,
    check_stride: int = 4,
    min_span: int = 48,
) -> list[CalibrationPoint]:
    """Evaluate a grid of `(kmer_len, window, min_kmer_repeats, sat_ratio)` settings.

    Args:
        tokenized_traces: Sequence of `(think_token_ids, closed_think)` tuples
            from baseline (non-Thanatos) runs on the target model.
        grid: Candidate `(k, w, r, sat_ratio)` tuples.
        check_stride: Online polling stride in tokens (default 4, matching C++).
        min_span: Minimum repeated span in tokens (default 48).
    """
    n_closed = sum(1 for _, cl in tokenized_traces if cl)
    n_unclosed = len(tokenized_traces) - n_closed
    out: list[CalibrationPoint] = []

    for k, w, r, s in grid:
        cfg = ThanatosConfig(
            kmer_len=k,
            window=w,
            min_kmer_repeats=r,
            min_span=min_span,
            sat_ratio=s,
            check_stride=check_stride,
        )
        unc_hits = 0
        cls_hits = 0
        cls_hit_lens: list[int] = []
        reasons: dict[str, int] = {}
        for tids, cl in tokenized_traces:
            res = scan_trace_tokens(tids, cfg, closed=cl)
            if res.triggered:
                if cl:
                    cls_hits += 1
                    cls_hit_lens.append(res.n_think_tokens)
                else:
                    unc_hits += 1
                reason = res.match.reason if res.match else "unknown"
                reasons[reason] = reasons.get(reason, 0) + 1
        cls_hit_lens.sort()
        med_cls = cls_hit_lens[len(cls_hit_lens) // 2] if cls_hit_lens else 0
        out.append(
            CalibrationPoint(
                kmer_len=k,
                window=w,
                min_kmer_repeats=r,
                sat_ratio=s,
                n_unclosed=n_unclosed,
                unclosed_hits=unc_hits,
                unclosed_capture_pct=100.0 * unc_hits / max(1, n_unclosed),
                n_closed=n_closed,
                closed_hits=cls_hits,
                closed_trigger_pct=100.0 * cls_hits / max(1, n_closed),
                median_closed_hit_len=med_cls,
                reasons=reasons,
            )
        )
    return out


def recommend_calibration(
    points: Sequence[CalibrationPoint],
    *,
    max_closed_trigger_pct: float = 3.0,
) -> CalibrationPoint | None:
    """Pick the highest unclosed-capture config under `max_closed_trigger_pct`."""
    eligible = [p for p in points if p.closed_trigger_pct <= max_closed_trigger_pct]
    pool = eligible if eligible else list(points)
    if not pool:
        return None
    return max(pool, key=lambda p: (p.unclosed_capture_pct, -p.closed_trigger_pct))


def _load_jsonl_traces(
    paths: Sequence[str | Path],
    tokenize_fn: Callable[[str], list[int]],
    *,
    text_key: str = "text",
    close_tag: str = "</think>",
    limit: int = 0,
) -> list[tuple[dict[str, Any], list[int], bool]]:
    rows: list[tuple[dict[str, Any], list[int], bool]] = []
    for p in paths:
        with open(p, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                raw = rec.get(text_key, rec.get("output", ""))
                body, closed = extract_think_text(raw, close_tag=close_tag)
                tids = tokenize_fn(body)
                rows.append((rec, tids, closed))
                if limit > 0 and len(rows) >= limit:
                    return rows
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Calibrate or audit Thanatos tail doomloop thresholds on baseline JSONL traces."
    )
    sub = ap.add_subparsers(dest="cmd", required=True)

    for name in ("calibrate", "audit"):
        sp = sub.add_parser(name)
        sp.add_argument("--traces", nargs="+", required=True, help="Baseline JSONL trace file(s) with `text` field")
        sp.add_argument("--tokenizer", required=True, help="HuggingFace model/tokenizer path or repo ID")
        sp.add_argument("--close-tag", default="</think>", help="End-of-thinking delimiter (default: </think>)")
        sp.add_argument("--stride", type=int, default=4, help="Online check stride in tokens (default: 4)")
        sp.add_argument("--limit", type=int, default=0, help="Optional max traces to scan (0 = all)")
        if name == "calibrate":
            sp.add_argument(
                "--max-closed-pct",
                type=float,
                default=3.0,
                help="Max closed-trace trigger %% for automatic recommendation (default: 3.0)",
            )
        else:
            sp.add_argument("--kmer-len", type=int, default=16)
            sp.add_argument("--window", type=int, default=4096)
            sp.add_argument("--repeats", type=int, default=12)
            sp.add_argument("--sat-ratio", type=float, default=0.30)
            sp.add_argument("--out-hits", default="", help="Optional JSONL path to write triggered trace records")

    args = ap.parse_args()
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise SystemExit("Install transformers (`pip install -e '.[hf]'`) to tokenize JSONL traces.") from exc

    tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
    tokenize_fn = lambda s: tok.encode(s, add_special_tokens=False)
    loaded = _load_jsonl_traces(args.traces, tokenize_fn, close_tag=args.close_tag, limit=args.limit)

    if args.cmd == "calibrate":
        pts = sweep_thanatos_thresholds([(tids, cl) for _, tids, cl in loaded], check_stride=args.stride)
        rec = recommend_calibration(pts, max_closed_trigger_pct=args.max_closed_pct)
        print(
            json.dumps(
                {
                    "n_traces": len(loaded),
                    "grid": [asdict(p) for p in pts],
                    "recommended": asdict(rec) if rec else None,
                },
                indent=2,
            )
        )
    else:
        cfg = ThanatosConfig(
            kmer_len=args.kmer_len,
            window=args.window,
            min_kmer_repeats=args.repeats,
            sat_ratio=args.sat_ratio,
            check_stride=args.stride,
        )
        hits = []
        unc_tot = unc_hits = cls_tot = cls_hits = 0
        for rec, tids, cl in loaded:
            res = scan_trace_tokens(tids, cfg, closed=cl)
            if cl:
                cls_tot += 1
            else:
                unc_tot += 1
            if res.triggered:
                if cl:
                    cls_hits += 1
                else:
                    unc_hits += 1
                hits.append(
                    {
                        "id": rec.get("id", ""),
                        "closed": cl,
                        "n_think_tokens": res.n_think_tokens,
                        "trigger_tok": res.trigger_tok,
                        "reason": res.match.reason if res.match else "",
                        "repeats": res.match.repeats if res.match else 0,
                        "unique_ratio": round(res.match.unique_ratio, 4) if res.match else 1.0,
                    }
                )
        if args.out_hits:
            Path(args.out_hits).write_text("\n".join(json.dumps(h) for h in hits) + ("\n" if hits else ""))
        print(
            json.dumps(
                {
                    "config": asdict(cfg),
                    "n_traces": len(loaded),
                    "unclosed_hits": f"{unc_hits}/{unc_tot} ({100.0 * unc_hits / max(1, unc_tot):.1f}%)",
                    "closed_hits": f"{cls_hits}/{cls_tot} ({100.0 * cls_hits / max(1, cls_tot):.2f}%)",
                    "total_hits": len(hits),
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
