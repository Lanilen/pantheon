"""Model-agnostic closed-loop generation engine with Pantheon supervision.

Works identically on ANY `ModelBackend` (`HFBackend`, `LooperBackend`, or custom adapters):
  - Thought-unit boundary stack (`BoundaryStack`) + optional entropy-fork pinning
  - 2-stage backtrack supervision (`strict_pre` early detector + `onset` confirmation + substantive check)
  - Exact cache rewind + optional latent carry-over (`CarryOverSpec`)
  - Continuous thinking-effort knob (`Delphi` convergence oracle closing `</think>` at natural breaks)
  - `PantheonKit`: 3-line high-level wrapper loading a full bundle directory with `"low" | "medium" | "high"` effort presets
"""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path
from typing import Protocol

import torch

from pantheon.backends.base import ModelBackend
from pantheon.boundaries import (
    BoundaryStack,
    classify_boundary,
    detect_lexical_backtrack,
    detect_strict_contradiction,
    has_substantive_realization,
)
from pantheon.gdn_gates import GDNHeadGates
from pantheon.model import Expert, PantheonMoE, PantheonSupervisor
from pantheon.types import (
    CarryOverSpec,
    GenerationConfig,
    GenerationResult,
    RewindEvent,
    StepTelemetry,
)


class Supervisor(Protocol):
    """Online metacognitive supervisor interface (`LexicalSupervisor` or `PantheonSupervisor`)."""

    def reset(self, prompt_anchor: torch.Tensor | None = None) -> None: ...

    def step(
        self,
        *,
        text_so_far: str,
        new_piece: str,
        telem: StepTelemetry,
        state_feat: torch.Tensor,
        h_t0: torch.Tensor | None,
        tokens_since_t0: int,
    ) -> tuple[bool, float, int, str]:
        """Return `(should_trigger, score, depth_back, reason)`."""
        ...


class LexicalSupervisor:
    """Zero-parameter baseline supervisor triggering on explicit lexical backtrack cues."""

    def __init__(self, lookback_chars: int = 160):
        self.lookback_chars = lookback_chars
        self._last_match_end = -1

    def reset(self, prompt_anchor: torch.Tensor | None = None) -> None:
        self._last_match_end = -1

    def on_rewind(self) -> None:
        self._last_match_end = -1

    def step(
        self,
        *,
        text_so_far: str,
        new_piece: str,
        telem: StepTelemetry,
        state_feat: torch.Tensor,
        h_t0: torch.Tensor | None,
        tokens_since_t0: int,
    ) -> tuple[bool, float, int, str]:
        m = detect_lexical_backtrack(text_so_far, lookback_chars=self.lookback_chars)
        if m is not None and m.char_end > self._last_match_end:
            self._last_match_end = m.char_end
            return True, 1.0, 0, f"lexical:{m.rule}:{m.matched_text.strip()!r}"
        return False, 0.0, 0, ""


def _sample_one(
    logits: torch.Tensor,
    temp: float,
    top_p: float,
    top_k: int,
    gen: torch.Generator,
    *,
    presence_penalty: float = 0.0,
    seen_ids: set[int] | None = None,
) -> int:
    lg = logits[0].float()
    if presence_penalty > 0.0 and seen_ids:
        lg = lg.clone()
        idx = torch.tensor(list(seen_ids), dtype=torch.long, device=lg.device)
        idx = idx[(idx >= 0) & (idx < lg.shape[-1])]
        if idx.numel() > 0:
            lg[idx] -= float(presence_penalty)
    if temp <= 0:
        return int(lg.argmax(-1).item())
    lg = lg / temp
    if top_k > 0:
        v, _ = lg.topk(min(top_k, lg.shape[-1]), -1)
        lg = lg.masked_fill(lg < v[-1], float("-inf"))
    probs = lg.softmax(-1)
    sp, si = probs.sort(-1, descending=True)
    keep = sp.cumsum(-1) - sp < top_p
    sp = sp * keep
    choice = torch.multinomial(sp / sp.sum().clamp_min(1e-12), 1, generator=gen)[0]
    return int(si[choice].item())


@torch.no_grad()
def generate(
    backend: ModelBackend,
    prompt: str,
    cfg: GenerationConfig | None = None,
    *,
    carry: CarryOverSpec | None = None,
    supervisor: Supervisor | None = None,
    confirm_supervisor: Supervisor | None = None,
    close_think_supervisor: Supervisor | None = None,
    messages: list[dict] | None = None,
) -> GenerationResult:
    """Run closed-loop Pantheon-supervised generation on ANY `ModelBackend`."""
    cfg = cfg or GenerationConfig()
    dev = backend.device
    stop_id = backend.stop_token_id
    think_end_id = backend.think_end_token_id

    prompt_ids = backend.encode_prompt(prompt, thinking=cfg.thinking, messages=messages)
    prompt_len = len(prompt_ids)

    sess_kw = dict(cfg.backend_kwargs)
    if carry is not None and carry.kind in ("workspace_entry", "gdn_plus_entry", "asymmetric_pass"):
        sess_kw.setdefault("extra_caches", 2)
    session = backend.new_session(**sess_kw)
    stack = BoundaryStack(max_checkpoints=cfg.max_checkpoints, min_unit_tokens=cfg.min_unit_tokens)
    gen = torch.Generator(device=dev).manual_seed(cfg.seed)

    # Prefill prompt, leaving a clean re-entry checkpoint on the final prompt token.
    if prompt_len >= 2:
        p_head = torch.tensor([prompt_ids[:-1]], dtype=torch.long, device=dev)
        _, _ = backend.step(session, p_head, is_prefill=True)
        snap_before_last = backend.snapshot(session, store_device=cfg.snap_device)
        last_tok_id = prompt_ids[-1]
        logits, telem = backend.step(
            session,
            torch.tensor([[last_tok_id]], dtype=torch.long, device=dev),
            is_prefill=False,
            in_think=bool(cfg.thinking),
        )
        abs_len_0 = prompt_len - 1
    else:
        ids = torch.tensor([prompt_ids], dtype=torch.long, device=dev)
        logits, telem = backend.step(session, ids, is_prefill=True)
        snap_before_last = backend.snapshot(session, store_device=cfg.snap_device)
        last_tok_id = prompt_ids[-1]
        abs_len_0 = prompt_len

    for sup in (supervisor, confirm_supervisor, close_think_supervisor):
        if sup is not None:
            sup.reset(prompt_anchor=telem.anchor[0])

    # Apply optional per-domain rewind guardrails and data-driven min_think floor.
    eff_max_rewinds = cfg.max_total_rewinds
    eff_max_depth: int | None = None
    eff_min_think = int(cfg.min_think_tokens)
    orig_pre_thr = getattr(supervisor, "threshold", None) if supervisor is not None else None
    routed_weights = getattr(supervisor, "last_route_weights", None) if supervisor is not None else None
    if not routed_weights and confirm_supervisor is not None:
        routed_weights = getattr(confirm_supervisor, "last_route_weights", None)
    if routed_weights:
        top_dom = max(routed_weights.items(), key=lambda kv: kv[1])[0]
        if top_dom in cfg.domain_max_rewinds:
            eff_max_rewinds = int(cfg.domain_max_rewinds[top_dom])
        if top_dom in cfg.domain_max_depth:
            eff_max_depth = int(cfg.domain_max_depth[top_dom])
        if top_dom in cfg.domain_pre_thresholds and supervisor is not None and hasattr(supervisor, "threshold"):
            supervisor.threshold = float(cfg.domain_pre_thresholds[top_dom])
        if cfg.domain_min_think_tokens:
            w_sum = sum(routed_weights.values())
            if w_sum > 0:
                weighted_floor = sum(
                    w * float(cfg.domain_min_think_tokens.get(d, cfg.min_think_tokens))
                    for d, w in routed_weights.items()
                ) / w_sum
                eff_min_think = max(eff_min_think, int(round(weighted_floor)))

    stack.push(
        gen_idx=0,
        abs_seq_len=abs_len_0,
        snapshot=snap_before_last,
        hidden_anchor=telem.hidden[0].cpu(),
        text_prefix_tail="",
        boundary_reason="prompt_end",
        force=True,
    )
    checkpoint_reentry_tok: dict[int, int] = {0: last_tok_id}

    gen_ids: list[int] = []
    gen_pieces: list[str] = []
    rewinds: list[RewindEvent] = []
    prev_state = None
    in_think = bool(cfg.thinking)
    close_think_armed = False
    closed_by_supervisor = False
    cooldown = 0
    total_steps = 0
    sum_used_T = 0
    n_t1_skips = 0
    peak_kv = session.seq_len

    pos_rewind_counts: dict[int, int] = {}
    pruned_fingerprints: set[tuple[int, str]] = set()

    # Crystallization window state (timing == "t2")
    crystal_active = False
    crystal_t1_idx = 0
    crystal_snap_t1 = None
    crystal_h_t1: torch.Tensor | None = None
    crystal_h_buf: list[torch.Tensor] = []
    crystal_reason = ""
    crystal_score = 0.0
    crystal_depth = 0
    crystal_confirmed = False

    finish = "length"

    try:
        while total_steps < cfg.max_new and len(gen_ids) < cfg.max_new:
            seen = set(gen_ids) if cfg.presence_penalty > 0.0 else None
            nxt = _sample_one(
                logits, cfg.temp, cfg.top_p, cfg.top_k, gen,
                presence_penalty=cfg.presence_penalty, seen_ids=seen,
            )
            gen_ids.append(nxt)
            piece = backend.decode_token(nxt)
            gen_pieces.append(piece)
            total_steps += 1

            if nxt == stop_id:
                finish = "stop"
                break
            if think_end_id is not None and nxt == think_end_id:
                in_think = False

            snap_before_nxt = None
            prev_text = "".join(gen_pieces[:-1])
            b_reason = classify_boundary(prev_text, piece)
            if b_reason is None and cfg.pin_entropy_thr is not None and telem.entropy >= cfg.pin_entropy_thr:
                b_reason = "uncertainty_fork"
            if b_reason is not None and stack.can_push(len(gen_ids)):
                snap_before_nxt = backend.snapshot(session, store_device=cfg.snap_device)

            # Advance backend by 1 token (`nxt`).
            logits, telem = backend.step(
                session, torch.tensor([[nxt]], dtype=torch.long, device=dev), is_prefill=False, in_think=in_think
            )
            peak_kv = max(peak_kv, session.seq_len)
            sum_used_T += telem.used_T
            if cfg.backend_kwargs.get("T", 1) > 1 and telem.used_T == 1:
                n_t1_skips += 1

            if snap_before_nxt is not None and not crystal_active:
                cp = stack.push(
                    gen_idx=len(gen_ids),
                    abs_seq_len=session.seq_len - 1,
                    snapshot=snap_before_nxt,
                    hidden_anchor=telem.hidden[0].cpu(),
                    text_prefix_tail="".join(gen_pieces),
                    boundary_reason=b_reason,
                )
                if cp is not None:
                    cp.rewind_count = pos_rewind_counts.get(cp.gen_idx, 0)
                    checkpoint_reentry_tok[cp.unit_id] = nxt

            latest_cp = stack.latest
            ref_t0 = latest_cp.snapshot if latest_cp is not None else None
            state_feat, prev_state = backend.extract_state_features(session, ref_t0, prev_state)

            # Keep optional `confirm_supervisor` synchronized every step so its GRU stays warm.
            confirm_pulled_now = False
            if confirm_supervisor is not None:
                toks_since_c = len(gen_ids) - (latest_cp.gen_idx if latest_cp is not None else 0)
                h_t0_c = latest_cp.hidden_anchor if latest_cp is not None else None
                confirm_pulled_now, _, _, _ = confirm_supervisor.step(
                    text_so_far="".join(gen_pieces),
                    new_piece=piece,
                    telem=telem,
                    state_feat=state_feat,
                    h_t0=h_t0_c,
                    tokens_since_t0=toks_since_c,
                )

            if cooldown > 0:
                cooldown -= 1

            # Continuous thinking-effort knob: close `</think>` cleanly at a line/paragraph break.
            if (
                close_think_supervisor is not None
                and in_think
                and not crystal_active
                and think_end_id is not None
                and len(gen_ids) >= eff_min_think
            ):
                if not close_think_armed:
                    toks_since_d = len(gen_ids) - (latest_cp.gen_idx if latest_cp is not None else 0)
                    h_t0_d = latest_cp.hidden_anchor if latest_cp is not None else None
                    should_close, _, _, _ = close_think_supervisor.step(
                        text_so_far="".join(gen_pieces),
                        new_piece=piece,
                        telem=telem,
                        state_feat=state_feat,
                        h_t0=h_t0_d,
                        tokens_since_t0=toks_since_d,
                    )
                    if should_close:
                        close_think_armed = True
                if close_think_armed and b_reason in ("newline", "paragraph"):
                    nl2 = backend.encode_text("\n\n") or backend.encode_text("\n")
                    for inj_tok in [think_end_id, *nl2]:
                        if total_steps >= cfg.max_new or len(gen_ids) >= cfg.max_new:
                            break
                        gen_ids.append(inj_tok)
                        gen_pieces.append(backend.decode_token(inj_tok))
                        total_steps += 1
                        logits, telem = backend.step(
                            session, torch.tensor([[inj_tok]], dtype=torch.long, device=dev), is_prefill=False, in_think=False
                        )
                        peak_kv = max(peak_kv, session.seq_len)
                        sum_used_T += telem.used_T
                    in_think = False
                    close_think_armed = False
                    closed_by_supervisor = True
                    continue

            # Handle active t2 crystallization window.
            if crystal_active:
                crystal_h_buf.append(telem.hidden[0].detach().clone())
                c_len = len(gen_ids) - crystal_t1_idx
                real_so_far = "".join(gen_pieces[crystal_t1_idx:])
                if cfg.require_confirm and not crystal_confirmed:
                    if detect_strict_contradiction(real_so_far, lookback_chars=len(real_so_far) + 16) is not None:
                        crystal_confirmed = True
                    elif (
                        confirm_supervisor is not None
                        and confirm_pulled_now
                        and detect_lexical_backtrack(real_so_far, lookback_chars=len(real_so_far) + 16) is not None
                    ):
                        crystal_confirmed = True

                substantive_ok = (not cfg.require_substantive) or has_substantive_realization(real_so_far)
                hit_boundary = c_len >= cfg.min_crystal_tokens and b_reason in ("sentence", "newline", "paragraph")
                c_end = (
                    hit_boundary and (substantive_ok or (cfg.require_confirm and not crystal_confirmed and c_len >= 24))
                ) or (c_len >= cfg.max_crystal_tokens)
                if c_end:
                    crystal_active = False
                    if cfg.require_confirm and not crystal_confirmed:
                        cooldown = cfg.cooldown_tokens
                        continue
                    if cfg.require_substantive and not has_substantive_realization(real_so_far):
                        cooldown = cfg.cooldown_tokens
                        continue
                    target = stack.select_rewind_target(
                        current_gen_idx=crystal_t1_idx,
                        min_rewind_tokens=cfg.min_rewind_tokens,
                        depth_back=(min(crystal_depth, eff_max_depth) if eff_max_depth is not None else crystal_depth),
                        max_rewinds_per_unit=cfg.max_rewinds_per_unit,
                    )
                    if target is not None and carry is not None and len(rewinds) < eff_max_rewinds:
                        pruned_txt = "".join(gen_pieces[target.gen_idx : crystal_t1_idx])
                        fp = (target.gen_idx, " ".join(pruned_txt.split())[:160])
                        if fp in pruned_fingerprints:
                            cooldown = cfg.cooldown_tokens
                            continue
                        pruned_fingerprints.add(fp)
                        snap_t2 = backend.snapshot(session, store_device=cfg.snap_device)
                        if carry.nav_source == "mean":
                            nav_vec = torch.stack(crystal_h_buf).mean(dim=0)
                        elif carry.nav_source == "delta" and crystal_h_t1 is not None:
                            nav_vec = telem.hidden[0].detach() - crystal_h_t1.to(telem.hidden.device)
                        else:
                            nav_vec = telem.hidden[0].detach()
                        c_stats = backend.restore(
                            session,
                            target.snapshot,
                            snap_t2=snap_t2,
                            snap_t1=crystal_snap_t1,
                            carry=carry,
                            nav_vec=nav_vec,
                        )
                        target.rewind_count += 1
                        pos_rewind_counts[target.gen_idx] = target.rewind_count
                        stack.truncate_after(target.gen_idx)
                        gen_ids = gen_ids[: target.gen_idx]
                        gen_pieces = gen_pieces[: target.gen_idx]
                        close_think_armed = False
                        for sup in (supervisor, confirm_supervisor, close_think_supervisor):
                            if sup is not None and hasattr(sup, "on_rewind"):
                                sup.on_rewind()
                        re_tok = checkpoint_reentry_tok[target.unit_id]
                        logits, telem = backend.step(
                            session,
                            torch.tensor([[re_tok]], dtype=torch.long, device=dev),
                            is_prefill=False,
                            in_think=in_think,
                        )
                        prev_state = None
                        cooldown = cfg.cooldown_tokens
                        rewinds.append(
                            RewindEvent(
                                rewind_idx=len(rewinds),
                                target_unit_id=target.unit_id,
                                t0_gen_idx=target.gen_idx,
                                t1_gen_idx=crystal_t1_idx,
                                t2_gen_idx=crystal_t1_idx + c_len,
                                reason=crystal_reason,
                                score=crystal_score,
                                pruned_text=pruned_txt,
                                realization_text=real_so_far,
                                carry_stats=c_stats,
                            )
                        )
                continue

            # Query primary backtrack supervisor.
            can_supervise = (
                supervisor is not None
                and carry is not None
                and cooldown == 0
                and len(rewinds) < eff_max_rewinds
                and (in_think or cfg.allow_rewind_outside_think)
            )
            if can_supervise:
                text_now = "".join(gen_pieces)
                toks_since = len(gen_ids) - (latest_cp.gen_idx if latest_cp is not None else 0)
                h_t0 = latest_cp.hidden_anchor if latest_cp is not None else None
                pull, score, depth_back, reason = supervisor.step(
                    text_so_far=text_now,
                    new_piece=piece,
                    telem=telem,
                    state_feat=state_feat,
                    h_t0=h_t0,
                    tokens_since_t0=toks_since,
                )
                if pull:
                    if eff_max_depth is not None and depth_back > eff_max_depth:
                        depth_back = eff_max_depth
                        reason = f"{reason}:cap={eff_max_depth}"
                    if carry.timing == "t2":
                        crystal_active = True
                        crystal_confirmed = False
                        crystal_t1_idx = len(gen_ids)
                        crystal_snap_t1 = backend.snapshot(session, store_device=cfg.snap_device)
                        crystal_h_t1 = telem.hidden[0].detach().cpu()
                        crystal_h_buf = [telem.hidden[0].detach().clone()]
                        crystal_reason = reason
                        crystal_score = score
                        crystal_depth = depth_back
                    else:
                        target = stack.select_rewind_target(
                            current_gen_idx=len(gen_ids),
                            min_rewind_tokens=cfg.min_rewind_tokens,
                            depth_back=depth_back,
                            max_rewinds_per_unit=cfg.max_rewinds_per_unit,
                        )
                        if target is not None:
                            snap_t1 = backend.snapshot(session, store_device=cfg.snap_device)
                            orig_len = len(gen_ids)
                            pruned_txt = "".join(gen_pieces[target.gen_idx :])
                            c_stats = backend.restore(
                                session,
                                target.snapshot,
                                snap_t2=snap_t1,
                                snap_t1=None,
                                carry=carry,
                                nav_vec=telem.hidden[0].detach(),
                            )
                            target.rewind_count += 1
                            pos_rewind_counts[target.gen_idx] = target.rewind_count
                            stack.truncate_after(target.gen_idx)
                            gen_ids = gen_ids[: target.gen_idx]
                            gen_pieces = gen_pieces[: target.gen_idx]
                            close_think_armed = False
                            for sup in (supervisor, confirm_supervisor, close_think_supervisor):
                                if sup is not None and hasattr(sup, "on_rewind"):
                                    sup.on_rewind()
                            re_tok = checkpoint_reentry_tok[target.unit_id]
                            logits, telem = backend.step(
                                session,
                                torch.tensor([[re_tok]], dtype=torch.long, device=dev),
                                is_prefill=False,
                                in_think=in_think,
                            )
                            prev_state = None
                            cooldown = cfg.cooldown_tokens
                            rewinds.append(
                                RewindEvent(
                                    rewind_idx=len(rewinds),
                                    target_unit_id=target.unit_id,
                                    t0_gen_idx=target.gen_idx,
                                    t1_gen_idx=orig_len,
                                    t2_gen_idx=orig_len,
                                    reason=reason,
                                    score=score,
                                    pruned_text=pruned_txt,
                                    realization_text="",
                                    carry_stats=c_stats,
                                )
                            )
    finally:
        if supervisor is not None and orig_pre_thr is not None and hasattr(supervisor, "threshold"):
            supervisor.threshold = orig_pre_thr

    return GenerationResult(
        prompt_len=prompt_len,
        final_ids=gen_ids,
        final_text="".join(gen_pieces),
        finish=finish,
        total_forward_steps=total_steps,
        final_kv_len=session.seq_len,
        peak_kv_len=peak_kv,
        rewinds=rewinds,
        mean_T=round(sum_used_T / max(1, total_steps), 3) if total_steps > 0 else 1.0,
        t1_skip_rate=round(n_t1_skips / max(1, total_steps), 4) if total_steps > 0 else 0.0,
        closed_by_supervisor=closed_by_supervisor,
    )


@dataclasses.dataclass(frozen=True)
class EffortPreset:
    """Calibrated operating point for Pantheon's continuous thinking-effort knob."""

    done_threshold: float | None
    min_think_tokens: int
    skip_thr: float | None = None
    skip_thr_answer: float | None = None
    pre_threshold: float = 0.72
    onset_threshold: float = 0.65


EFFORT_PRESETS: dict[str, EffortPreset] = {
    "off":    EffortPreset(done_threshold=None, min_think_tokens=96,  skip_thr=None, skip_thr_answer=None),
    "low":    EffortPreset(done_threshold=0.35, min_think_tokens=48,  skip_thr=None, skip_thr_answer=None),
    "medium": EffortPreset(done_threshold=0.80, min_think_tokens=80,  skip_thr=None, skip_thr_answer=None),
    "high":   EffortPreset(done_threshold=0.98, min_think_tokens=160, skip_thr=None, skip_thr_answer=None),
}

DEFAULT_DOMAIN_PRE_THRESHOLDS: dict[str, float] = {
    "artemis": 0.85,
    "hephaestus": 0.85,
}
# Code synthesis domains default to Delphi-only (0 unguided rewinds; rewinds stay on for reasoning domains).
DEFAULT_DOMAIN_MAX_REWINDS: dict[str, int] = {
    "artemis": 0,
    "hephaestus": 0,
}


EFFORT_FLOOR_SCALES: dict[str, float] = {
    "off": 1.0,
    "low": 0.5,
    "medium": 0.8,
    "high": 1.0,
}


class PantheonKit:
    """High-level 3-line interface to load a Pantheon bundle and run supervised generation."""

    def __init__(
        self,
        *,
        pre_model: PantheonMoE | Expert | None = None,
        onset_model: PantheonMoE | Expert | None = None,
        done_model: Expert | None = None,
        gdn_gates: GDNHeadGates | None = None,
        has_trained_depth: bool = False,
        min_unit_tokens: int = 8,
        domain_think_quantiles: dict[str, dict] | None = None,
        device: str = "cuda",
    ):
        self.pre_model = pre_model
        self.onset_model = onset_model
        self.done_model = done_model
        self.gdn_gates = gdn_gates
        self.has_trained_depth = bool(has_trained_depth)
        self.min_unit_tokens = int(min_unit_tokens)
        self.domain_think_quantiles = dict(domain_think_quantiles or {})
        self.device = device

    @classmethod
    def load(
        cls,
        bundle_root: str | Path,
        *,
        gdn_gates_path: str | Path | None = None,
        device: str = "cuda",
    ) -> "PantheonKit":
        """Load `strict_pre/`, `onset/`, `delphi.safetensors` (or legacy `convergence.safetensors`), and optional `gdn_gates`."""
        root = Path(bundle_root)
        pre = None
        has_trained_depth = False
        min_unit_tokens = 8
        pre_meta_path = root / "strict_pre" / "bundle.json"
        if pre_meta_path.exists():
            pre = PantheonMoE.load_bundle(root / "strict_pre", device=device)
            with open(pre_meta_path) as f:
                pre_meta = json.load(f)
            has_trained_depth = bool(pre_meta.get("has_trained_depth", False))
            min_unit_tokens = int(pre_meta.get("min_unit_tokens", 8))

        onset = PantheonMoE.load_bundle(root / "onset", device=device) if (root / "onset" / "bundle.json").exists() else None

        done = None
        domain_think_quantiles: dict[str, dict] = {}
        for cand in ("delphi.safetensors", "convergence.safetensors", "athena_done_dodekatheon.safetensors", "athena_done.safetensors"):
            cpath = root / cand
            if cpath.exists():
                done = Expert.load(cpath, device=device)
                meta_p = cpath.with_suffix(".json")
                if meta_p.exists():
                    with open(meta_p) as f:
                        cmeta = json.load(f)
                    domain_think_quantiles = dict(cmeta.get("domain_think_quantiles") or {})
                break

        gates = None
        if gdn_gates_path is not None:
            gates = GDNHeadGates.load(str(gdn_gates_path), device=device)
        elif (root / "gdn_gates.safetensors").exists():
            gates = GDNHeadGates.load(str(root / "gdn_gates.safetensors"), device=device)

        return cls(
            pre_model=pre,
            onset_model=onset,
            done_model=done,
            gdn_gates=gates,
            has_trained_depth=has_trained_depth,
            min_unit_tokens=min_unit_tokens,
            domain_think_quantiles=domain_think_quantiles,
            device=device,
        )

    def domain_min_think_for_effort(self, effort: str) -> dict[str, int]:
        """Derive per-domain minimum think floors from empirical bundle closure `p10` quantiles."""
        scale = EFFORT_FLOOR_SCALES.get(effort, 1.0)
        preset_floor = EFFORT_PRESETS[effort].min_think_tokens if effort in EFFORT_PRESETS else 96
        out: dict[str, int] = {}
        for name, q in self.domain_think_quantiles.items():
            if "p10" in q:
                out[name] = max(preset_floor, int(round(scale * float(q["p10"]))))
        return out

    def generate(
        self,
        backend: ModelBackend,
        prompt: str,
        *,
        effort: str = "medium",
        max_new: int = 1024,
        thinking: bool = True,
        temp: float = 0.0,
        top_p: float = 0.95,
        top_k: int = 20,
        presence_penalty: float = 0.0,
        seed: int = 0,
        messages: list[dict] | None = None,
        backend_kwargs: dict | None = None,
    ) -> GenerationResult:
        """Run full Pantheon supervision with a named thinking-effort level (`low|medium|high|off`)."""
        if effort not in EFFORT_PRESETS:
            raise ValueError(f"Unknown effort preset {effort!r}; choose from {list(EFFORT_PRESETS)}")
        preset = EFFORT_PRESETS[effort]

        pre_sup = (
            PantheonSupervisor(
                self.pre_model,
                threshold=preset.pre_threshold,
                min_consecutive=2,
                device=self.device,
                label="pre",
                use_depth_head=self.has_trained_depth,
            )
            if (thinking and self.pre_model is not None)
            else None
        )
        onset_sup = (
            PantheonSupervisor(self.onset_model, threshold=preset.onset_threshold, min_consecutive=2, device=self.device, label="onset")
            if (thinking and self.onset_model is not None)
            else None
        )
        done_sup = (
            PantheonSupervisor(self.done_model, threshold=preset.done_threshold, min_consecutive=3, device=self.device, label="done")
            if (thinking and self.done_model is not None and preset.done_threshold is not None)
            else None
        )

        # Pick GDN carryover automatically if the backend exposes recurrent state features, else hard KV rewind.
        if backend.state_feature_dim > 0:
            carry = CarryOverSpec(
                kind="gdn_blend",
                timing="t2",
                alpha=0.85,
                per_head_alpha=(self.gdn_gates.as_layer_dict() if self.gdn_gates is not None else None),
                norm_preserve=True,
            )
        else:
            carry = CarryOverSpec(kind="hard", timing="t2")

        bkw = dict(backend_kwargs or {})
        if not thinking:
            bkw.setdefault("T", 1)
        else:
            if preset.skip_thr is not None:
                bkw.setdefault("skip_thr", preset.skip_thr)
            if preset.skip_thr_answer is not None:
                bkw.setdefault("skip_thr_answer", preset.skip_thr_answer)

        cfg = GenerationConfig(
            thinking=thinking,
            max_new=max_new,
            temp=temp,
            top_p=top_p,
            top_k=top_k,
            presence_penalty=presence_penalty,
            seed=seed,
            min_unit_tokens=self.min_unit_tokens,
            require_confirm=(pre_sup is not None and onset_sup is not None),
            require_substantive=(pre_sup is not None),
            pin_entropy_thr=(1.5 if pre_sup is not None else None),
            domain_pre_thresholds=dict(DEFAULT_DOMAIN_PRE_THRESHOLDS),
            domain_max_rewinds=dict(DEFAULT_DOMAIN_MAX_REWINDS),
            min_think_tokens=preset.min_think_tokens,
            domain_min_think_tokens=self.domain_min_think_for_effort(effort),
            backend_kwargs=bkw,
        )
        return generate(
            backend,
            prompt,
            cfg,
            carry=(carry if pre_sup is not None else None),
            supervisor=pre_sup,
            confirm_supervisor=onset_sup,
            close_think_supervisor=done_sup,
            messages=messages,
        )
