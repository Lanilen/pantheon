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

import torch

from pantheon.backends.base import ModelBackend
from pantheon.boundaries import BoundaryStack, classify_boundary, find_all_lexical_backtracks
from pantheon.types import pack_scalars


@torch.no_grad()
def harvest_traces(
    backend: ModelBackend,
    items: list[dict],
    *,
    max_new: int = 640,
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
    """
    dev = backend.device
    stop_id = backend.stop_token_id
    think_end_id = backend.think_end_token_id
    traces: list[dict] = []

    for idx, it in enumerate(items):
        msgs = it.get("messages")
        if msgs is None:
            msgs = []
            if it.get("system"):
                msgs.append({"role": "system", "content": it["system"]})
            msgs.append({"role": "user", "content": it["prompt"]})
        prompt_ids = backend.encode_prompt(it.get("prompt", ""), thinking=True, messages=msgs)
        prompt_len = len(prompt_ids)

        session = backend.new_session(**(backend_kwargs or {}))
        stack = BoundaryStack(max_checkpoints=32, min_unit_tokens=8)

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

        for step in range(max_new):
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

            logits, telem = backend.step(
                session,
                torch.tensor([[nxt]], dtype=torch.long, device=dev),
                is_prefill=False,
                in_think=(think_close_idx is None),
            )
            sum_used_T += telem.used_T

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
                stack.push(
                    gen_idx=len(gen_ids),
                    abs_seq_len=session.seq_len,
                    snapshot=backend.snapshot(session, store_device="cpu"),
                    hidden_anchor=telem.hidden[0].detach().cpu(),
                    boundary_reason=b_reason,
                )

        n_steps = len(h_list)
        if n_steps < min_tokens:
            continue

        full_text = "".join(gen_pieces)
        matches = find_all_lexical_backtracks(full_text)
        bt_tok_indices: list[int] = []
        labels_onset = torch.zeros(n_steps, dtype=torch.float32)
        labels_lead = torch.zeros(n_steps, dtype=torch.float32)
        for m in matches:
            tok_idx = 0
            for i, cs in enumerate(piece_char_starts[:n_steps]):
                if cs <= m.char_start:
                    tok_idx = i
                else:
                    break
            bt_tok_indices.append(tok_idx)
            labels_onset[max(0, tok_idx - 1) : min(n_steps, tok_idx + post_tokens + 1)] = 1.0
            labels_lead[max(0, tok_idx - lead_tokens) : min(n_steps, tok_idx + 1)] = 1.0

        labels_done = torch.zeros(n_steps, dtype=torch.float32)
        if think_close_idx is not None and think_close_idx >= 12:
            c_idx = min(think_close_idx, n_steps)
            labels_done[max(0, c_idx - done_window) : c_idx] = 1.0

        traces.append({
            "id": it.get("id", f"item_{idx}"),
            "domain": it.get("domain", "general"),
            "finish": finish,
            "think_closed": think_close_idx is not None,
            "think_close_idx": think_close_idx,
            "mean_T": round(sum_used_T / max(1, n_steps), 3),
            "prompt_anchor": prompt_anchor,
            "h_t": torch.stack(h_list),
            "h_t0": torch.stack(h0_list),
            "state_feat": torch.stack(st_list),
            "scalar_feat": torch.stack(sc_list),
            "label_onset": labels_onset,
            "label_lead": labels_lead,
            "label_done": labels_done,
            "bt_tok_indices": bt_tok_indices,
        })
    return traces
