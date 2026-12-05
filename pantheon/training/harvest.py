"""Model-agnostic trace & internal-state harvesting for training Pantheon on ANY `ModelBackend`.

Runs greedy `<think>` rollouts on disjoint prompts, capturing:
  - `prompt_anchor` (d_model,) — prelude/anchor representation for domain routing
  - `h_t` (L, d_model)         — monitored hidden states
  - `h_t0` (L, d_model)        — hidden state pinned at the most recent thought-unit boundary
  - `state_feat` (L, D_state)  — optional recurrent/GDN cache dynamics (`(L, 0)` for pure-KV models)
  - `scalar_feat` (L, 6)       — architecture-agnostic uncertainty & pacing scalars
  - `label_onset`, `label_lead`, `label_done`, `bt_tok_indices`, `think_close_idx`
"""
from __future__ import annotations

import math

import torch

from pantheon.backends.base import ModelBackend
from pantheon.boundaries import (
    BoundaryStack,
    classify_boundary,
    find_all_lexical_backtracks,
    find_all_strict_contradictions,
    infer_rewind_depth,
)
from pantheon.types import pack_scalars


def _has_repetition_stall(
    gen_ids: list[int],
    *,
    ngram: int = 32,
    repeats: int = 3,
    window: int = 512,
) -> bool:
    """Return True if the tail `ngram` has already occurred `>= repeats` times recently."""
    if ngram <= 0 or repeats <= 1 or len(gen_ids) < ngram * (repeats + 1):
        return False
    tail = tuple(gen_ids[-ngram:])
    lo = max(0, len(gen_ids) - window)
    seg = gen_ids[lo : len(gen_ids) - ngram]
    hits = 0
    end = len(seg) - ngram + 1
    i = 0
    while i < end:
        if tuple(seg[i : i + ngram]) == tail:
            hits += 1
            if hits >= repeats:
                return True
            i += ngram
        else:
            i += 1
    return False


def compute_adaptive_cap(
    closed_lengths: list[int],
    *,
    min_cap: int = 1024,
    max_cap: int = 4096,
    multiplier: float = 2.0,
    min_closed: int = 3,
) -> int:
    """Derive a domain's harvest cap from its empirical p90 closed `</think>` length."""
    if len(closed_lengths) < min_closed:
        return int(max_cap)
    s = sorted(float(x) for x in closed_lengths)
    pos = 0.9 * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    p90 = s[lo] + (pos - lo) * (s[hi] - s[lo])
    cap = int(math.ceil(float(multiplier) * p90))
    return max(int(min_cap), min(int(max_cap), cap))


def _char_to_tok_idx(char_start: int, piece_char_starts: list[int], n_steps: int) -> int:
    tok_idx = 0
    for i, cs in enumerate(piece_char_starts[:n_steps]):
        if cs <= char_start:
            tok_idx = i
        else:
            break
    return tok_idx


@torch.no_grad()
def harvest_traces(
    backend: ModelBackend,
    items: list[dict],
    *,
    max_new: int = 640,
    adaptive_cap: bool = False,
    min_cap: int = 1024,
    max_cap: int = 4096,
    pilot_n: int = 6,
    cap_multiplier: float = 2.0,
    stall_ngram: int = 32,
    stall_repeats: int = 3,
    min_unit_tokens: int = 16,
    min_rewind_tokens: int = 12,
    strict_pre_only_contradictions: bool = True,
    lead_tokens: int = 6,
    post_tokens: int = 3,
    done_window: int = 8,
    min_tokens: int = 16,
    backend_kwargs: dict | None = None,
) -> list[dict]:
    """Harvest labeled internal-state traces from ANY `ModelBackend`.

    Each entry in `items` is a dict with:
      - `"prompt"` (str) or `"messages"` (list[dict])
      - optional `"id"` (str), `"domain"` (str), `"system"` (str)

    When `adaptive_cap=True`, runs the first `pilot_n` items at `max_cap` (with repetition-stall
    cutoff) and then updates each subsequent item's cap from the domain's running empirical
    `clamp(ceil(cap_multiplier * p90(think_close_idx)), min_cap, max_cap)`.
    """
    dev = backend.device
    stop_id = backend.stop_token_id
    think_end_id = backend.think_end_token_id
    traces: list[dict] = []
    closed_lengths: list[int] = []

    for idx, it in enumerate(items):
        msgs = it.get("messages")
        if msgs is None:
            msgs = []
            if it.get("system"):
                msgs.append({"role": "system", "content": it["system"]})
            msgs.append({"role": "user", "content": it["prompt"]})
        prompt_ids = backend.encode_prompt(it.get("prompt", ""), thinking=True, messages=msgs)
        prompt_len = len(prompt_ids)

        if adaptive_cap:
            eff_cap = (
                int(max_cap)
                if idx < pilot_n
                else compute_adaptive_cap(
                    closed_lengths, min_cap=min_cap, max_cap=max_cap, multiplier=cap_multiplier
                )
            )
        else:
            eff_cap = int(max_new)

        session = backend.new_session(**(backend_kwargs or {}))
        stack = BoundaryStack(max_checkpoints=32, min_unit_tokens=min_unit_tokens)
        unit_history: list[tuple[int, str]] = [(0, "prompt_end")]

        ids = torch.tensor([prompt_ids], dtype=torch.long, device=dev)
        logits, telem = backend.step(session, ids, is_prefill=True)
        prompt_anchor = telem.anchor[0].detach().to(torch.float16).cpu()

        stack.push(
            gen_idx=0,
            abs_seq_len=prompt_len,
            snapshot=backend.snapshot(session, store_device="cpu"),
            hidden_anchor=telem.hidden[0].detach().cpu(),
            boundary_reason="prompt_end",
            force=True,
        )

        gen_ids: list[int] = []
        gen_pieces: list[str] = []
        piece_char_starts: list[int] = []
        char_cursor = 0
        h_list, h0_list, st_list, sc_list = [], [], [], []
        prev_state = None
        finish = "length"
        think_close_idx: int | None = None
        sum_used_T = 0
        n_t1_skips = 0
        req_T = int((backend_kwargs or {}).get("T", 1))

        for step in range(eff_cap):
            nxt = int(logits[0].argmax(-1).item())
            piece = backend.decode_token(nxt)
            gen_ids.append(nxt)
            gen_pieces.append(piece)
            piece_char_starts.append(char_cursor)
            char_cursor += len(piece)

            if think_end_id is not None and nxt == think_end_id and think_close_idx is None:
                think_close_idx = step
            if nxt == stop_id:
                finish = "stop"
                break
            if (
                adaptive_cap
                and stall_ngram > 0
                and (step + 1) % 16 == 0
                and _has_repetition_stall(gen_ids, ngram=stall_ngram, repeats=stall_repeats)
            ):
                finish = "stall"
                break

            logits, telem = backend.step(
                session,
                torch.tensor([[nxt]], dtype=torch.long, device=dev),
                is_prefill=False,
                in_think=(think_close_idx is None),
            )
            sum_used_T += telem.used_T
            if req_T > 1 and telem.used_T == 1:
                n_t1_skips += 1

            latest_cp = stack.latest
            ref_t0 = latest_cp.snapshot if latest_cp is not None else None
            h_t0 = latest_cp.hidden_anchor if latest_cp is not None else telem.hidden[0].detach().cpu()
            toks_since = len(gen_ids) - (latest_cp.gen_idx if latest_cp is not None else 0)
            state_feat, prev_state = backend.extract_state_features(session, ref_t0, prev_state)

            h_list.append(telem.hidden[0].detach().to(torch.float16).cpu())
            h0_list.append(h_t0.to(torch.float16).cpu())
            st_list.append(state_feat.detach().to(torch.float16).cpu())
            sc_list.append(pack_scalars(telem, toks_since, device="cpu"))

            prev_text = "".join(gen_pieces[:-1])
            b_reason = classify_boundary(prev_text, piece)
            if b_reason is not None and stack.can_push(len(gen_ids)):
                cp = stack.push(
                    gen_idx=len(gen_ids),
                    abs_seq_len=session.seq_len,
                    snapshot=backend.snapshot(session, store_device="cpu"),
                    hidden_anchor=telem.hidden[0].detach().cpu(),
                    boundary_reason=b_reason,
                )
                if cp is not None:
                    unit_history.append((cp.gen_idx, b_reason))

        if think_close_idx is not None and think_close_idx >= 12:
            closed_lengths.append(int(think_close_idx))

        n_steps = len(h_list)
        if n_steps < min_tokens:
            continue

        full_text = "".join(gen_pieces)
        all_matches = find_all_lexical_backtracks(full_text)
        strict_matches = (
            find_all_strict_contradictions(full_text) if strict_pre_only_contradictions else all_matches
        )

        bt_tok_indices: list[int] = []
        labels_onset = torch.zeros(n_steps, dtype=torch.float32)
        labels_lead = torch.zeros(n_steps, dtype=torch.float32)
        for m in all_matches:
            tok_idx = _char_to_tok_idx(m.char_start, piece_char_starts, n_steps)
            bt_tok_indices.append(tok_idx)
            labels_onset[max(0, tok_idx - 1) : min(n_steps, tok_idx + post_tokens + 1)] = 1.0
            labels_lead[max(0, tok_idx - lead_tokens) : min(n_steps, tok_idx + 1)] = 1.0

        strict_bt_tok_indices: list[int] = []
        labels_strict_pre = torch.zeros(n_steps, dtype=torch.float32)
        labels_depth = torch.full((n_steps,), -100, dtype=torch.long)
        depth_targets: list[tuple[int, int]] = []
        for m in strict_matches:
            tok_idx = _char_to_tok_idx(m.char_start, piece_char_starts, n_steps)
            # Only supervise strict_pre inside `<think>` (if closed) so answer text isn't labeled.
            if think_close_idx is not None and tok_idx >= think_close_idx:
                continue
            strict_bt_tok_indices.append(tok_idx)
            lo = max(0, tok_idx - lead_tokens)
            hi = max(0, min(n_steps, tok_idx))
            if hi > lo:
                labels_strict_pre[lo:hi] = 1.0
                d_tgt = infer_rewind_depth(
                    full_text,
                    m,
                    tok_idx,
                    piece_char_starts,
                    unit_history,
                    min_rewind_tokens=min_rewind_tokens,
                    max_depth=2,
                )
                labels_depth[lo:hi] = int(d_tgt)
                depth_targets.append((tok_idx, int(d_tgt)))

        labels_done = torch.zeros(n_steps, dtype=torch.float32)
        if think_close_idx is not None and think_close_idx >= 12:
            c_idx = min(think_close_idx, n_steps)
            labels_done[max(0, c_idx - done_window) : c_idx] = 1.0

        traces.append({
            "id": it.get("id", f"item_{idx}"),
            "domain": it.get("domain", "general"),
            "finish": finish,
            "used_cap": eff_cap,
            "think_closed": think_close_idx is not None,
            "think_close_idx": think_close_idx,
            "mean_T": round(sum_used_T / max(1, n_steps), 3),
            "t1_skip_rate": round(n_t1_skips / max(1, n_steps), 4),
            "min_unit_tokens": int(min_unit_tokens),
            "prompt_anchor": prompt_anchor,
            "h_t": torch.stack(h_list),
            "h_t0": torch.stack(h0_list),
            "state_feat": torch.stack(st_list),
            "scalar_feat": torch.stack(sc_list),
            "label_onset": labels_onset,
            "label_lead": labels_lead,
            "label_strict_pre": labels_strict_pre,
            "label_depth": labels_depth,
            "label_done": labels_done,
            "bt_tok_indices": bt_tok_indices,
            "strict_bt_tok_indices": strict_bt_tok_indices,
            "depth_targets": depth_targets,
        })
    return traces
