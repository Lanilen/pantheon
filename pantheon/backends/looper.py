"""Optional Pantheon backend for `looper` recurrent-depth models (e.g. `LoopedQwen35`).

`looper` is imported lazily ONLY when `LooperBackend` is instantiated, so the core `pantheon`
package has zero hard dependency on `looper`.

Supports:
  - Adaptive recurrent depth (`T`, `halt_thr` via `HaltingHead`)
  - Optional pass-0 `T=1` `SkipGateHead` with exact multi-pass cache synchronization
  - All three latent carry-over hooks (Hook A: GDN fast-weight surgery, Hook B: WorkspaceEntry
    realization injection, Hook C: asymmetric pass blending)
"""
from __future__ import annotations

from typing import Any

import torch

from pantheon.backends.base import BackendSession, ModelBackend, logit_uncertainty, resolve_special_token_ids
from pantheon.cache import (
    CacheSnapshot,
    apply_gdn_carryover,
    gdn_state_features,
    is_kv_layer,
    is_linear_layer,
    restore_cache,
    snapshot_caches,
)
from pantheon.types import CarryOverSpec, StepTelemetry


def loopcd(m_last: torch.Tensor, m_ref: torch.Tensor, omega: float) -> torch.Tensor:
    """RMS-matched LoopCD readout nudge matching `looper.model.loopcd` bit-for-bit."""
    if not omega:
        return m_last
    h = m_last.float() + float(omega) * (m_last.float() - m_ref.float())
    rms_orig = torch.sqrt(m_last.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    rms_new = torch.sqrt(h.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    return (h * (rms_orig / rms_new)).to(m_last.dtype)


@torch.no_grad()
def _copy_state_dict_or_tensor(src, dst) -> None:
    if isinstance(src, dict) and isinstance(dst, dict):
        for k, v in src.items():
            if v is None:
                continue
            if k in dst and dst[k] is not None:
                dst[k].copy_(v)
            else:
                dst[k] = v.clone()
    elif src is not None and dst is not None:
        dst.copy_(src)


@torch.no_grad()
def snapshot_gdn_states(cache, core_start: int, core_end: int) -> dict[int, tuple]:
    """Snapshot `(conv_states, recurrent_states)` for linear layers in `[core_start, core_end)`."""
    snap: dict[int, tuple] = {}
    layers = getattr(cache, "layers", None)
    if layers is None:
        return snap
    for il in range(core_start, min(core_end, len(layers))):
        ls = layers[il]
        if not is_linear_layer(ls):
            continue
        cs = (
            {k: (v.clone() if v is not None else None) for k, v in ls.conv_states.items()}
            if isinstance(ls.conv_states, dict)
            else (ls.conv_states.clone() if ls.conv_states is not None else None)
        )
        rs = (
            {k: (v.clone() if v is not None else None) for k, v in ls.recurrent_states.items()}
            if isinstance(ls.recurrent_states, dict)
            else (ls.recurrent_states.clone() if ls.recurrent_states is not None else None)
        )
        snap[il] = (cs, rs)
    return snap


@torch.no_grad()
def restore_gdn_states(cache, snap: dict[int, tuple], core_start: int, core_end: int) -> None:
    """Restore snapshotted GDN `(conv_states, recurrent_states)` into `cache` in-place."""
    layers = getattr(cache, "layers", None)
    if layers is None:
        return
    for il, (cs, rs) in snap.items():
        if il < core_start or il >= core_end or il >= len(layers):
            continue
        lp = layers[il]
        if not is_linear_layer(lp):
            continue
        if isinstance(cs, dict) and isinstance(lp.conv_states, dict):
            _copy_state_dict_or_tensor(cs, lp.conv_states)
            _copy_state_dict_or_tensor(rs, lp.recurrent_states)
            if hasattr(lp, "has_previous_state"):
                for k, v in cs.items():
                    if v is not None:
                        lp.has_previous_state[k] = True
                        if hasattr(lp, "is_conv_states_initialized"):
                            lp.is_conv_states_initialized[k] = True
            if hasattr(lp, "is_recurrent_states_initialized") and isinstance(rs, dict):
                for k, v in rs.items():
                    if v is not None:
                        lp.is_recurrent_states_initialized[k] = True
        else:
            if cs is not None:
                if lp.conv_states is not None:
                    lp.conv_states.copy_(cs)
                else:
                    lp.conv_states = cs.clone()
            if rs is not None:
                if lp.recurrent_states is not None:
                    lp.recurrent_states.copy_(rs)
                else:
                    lp.recurrent_states = rs.clone()


@torch.no_grad()
def commit_gdn_b1(caches: list, picked_p: int, core_start: int, core_end: int) -> None:
    """Single Committed GDN State (`B=1`): commit winning pass `picked_p`'s GDN states into `caches[0]`."""
    if picked_p == 0 or picked_p >= len(caches):
        return
    c0, cp = caches[0], caches[picked_p]
    l0s = getattr(c0, "layers", None)
    lps = getattr(cp, "layers", None)
    if l0s is None or lps is None:
        return
    for il in range(core_start, min(core_end, len(l0s), len(lps))):
        dst, src = l0s[il], lps[il]
        if not (is_linear_layer(dst) and is_linear_layer(src)):
            continue
        _copy_state_dict_or_tensor(src.conv_states, dst.conv_states)
        _copy_state_dict_or_tensor(src.recurrent_states, dst.recurrent_states)


@torch.no_grad()
def sync_kv_only(
    caches: list,
    src_idx: int,
    dst_start: int,
    core_start: int,
    core_end: int,
) -> None:
    """Append `caches[src_idx]`'s newest KV slice to skipped pass caches (never touches GDN)."""
    if dst_start >= len(caches) or src_idx >= len(caches):
        return
    csrc = caches[src_idx]
    for p in range(dst_start, len(caches)):
        cp = caches[p]
        for il in range(core_start, core_end):
            if il >= len(csrc.layers) or il >= len(cp.layers):
                continue
            ls = csrc.layers[il]
            lp = cp.layers[il]
            if is_kv_layer(ls) and ls.keys is not None and ls.keys.numel() > 0:
                k_new = ls.keys[:, :, -1:, :]
                v_new = ls.values[:, :, -1:, :]
                if getattr(lp, "keys", None) is None or lp.keys.numel() == 0:
                    lp.keys = k_new.clone()
                    lp.values = v_new.clone()
                else:
                    lp.keys = torch.cat([lp.keys, k_new], dim=2)
                    lp.values = torch.cat([lp.values, v_new], dim=2)


@torch.no_grad()
def sync_pass_caches(
    caches: list,
    src_idx: int,
    dst_start: int,
    core_start: int,
    core_end: int,
) -> None:
    """Keep skipped pass caches exact-length aligned with `caches[src_idx]` after early exit."""
    if dst_start >= len(caches) or src_idx >= len(caches):
        return
    csrc = caches[src_idx]
    for p in range(dst_start, len(caches)):
        cp = caches[p]
        for il in range(core_start, core_end):
            if il >= len(csrc.layers) or il >= len(cp.layers):
                continue
            ls = csrc.layers[il]
            lp = cp.layers[il]
            if is_kv_layer(ls) and ls.keys is not None and ls.keys.numel() > 0:
                k_new = ls.keys[:, :, -1:, :]
                v_new = ls.values[:, :, -1:, :]
                if getattr(lp, "keys", None) is None or lp.keys.numel() == 0:
                    lp.keys = k_new.clone()
                    lp.values = v_new.clone()
                else:
                    lp.keys = torch.cat([lp.keys, k_new], dim=2)
                    lp.values = torch.cat([lp.values, v_new], dim=2)
            elif is_linear_layer(ls) and is_linear_layer(lp):
                if isinstance(ls.conv_states, dict) and isinstance(lp.conv_states, dict):
                    for k, v in ls.conv_states.items():
                        if k in lp.conv_states and lp.conv_states[k] is not None and v is not None:
                            lp.conv_states[k].copy_(v)
                    for k, v in ls.recurrent_states.items():
                        if k in lp.recurrent_states and lp.recurrent_states[k] is not None and v is not None:
                            lp.recurrent_states[k].copy_(v)
                else:
                    if ls.conv_states is not None and lp.conv_states is not None:
                        lp.conv_states.copy_(ls.conv_states)
                    if ls.recurrent_states is not None and lp.recurrent_states is not None:
                        lp.recurrent_states.copy_(ls.recurrent_states)


class _NavInjector:
    """Manages temporary post-rewind Hook B (`WorkspaceEntry`) steering vectors."""

    def __init__(self):
        self.m_nav: torch.Tensor | None = None
        self.steps_left: int = 0
        self.total_steps: int = 0
        self.entry_scale: float = 1.0
        self.entry_decay: str = "linear"

    def reset(self) -> None:
        self.m_nav = None
        self.steps_left = 0
        self.total_steps = 0

    def arm(self, nav_vec: torch.Tensor, spec: CarryOverSpec) -> None:
        self.m_nav = nav_vec.detach().clone()
        self.steps_left = spec.inject_steps
        self.total_steps = spec.inject_steps
        self.entry_scale = spec.entry_scale
        self.entry_decay = spec.entry_decay

    def consume(self) -> tuple[torch.Tensor | None, float]:
        if self.m_nav is None or self.steps_left <= 0:
            return None, 0.0
        if self.entry_decay == "constant":
            w = self.entry_scale
        elif self.entry_decay == "exp":
            w = self.entry_scale * (0.5 ** (self.total_steps - self.steps_left))
        else:
            w = self.entry_scale * (self.steps_left / max(1, self.total_steps))
        vec = self.m_nav
        self.steps_left -= 1
        if self.steps_left <= 0:
            self.m_nav = None
        return vec, w


class LooperBackend(ModelBackend):
    """Pantheon backend wrapping a `looper` recurrent-depth model + optional `SkipGateHead`."""

    def __init__(
        self,
        lm,
        tokenizer,
        *,
        T: int = 4,
        halt_thr: float | None = 0.98,
        omega: float = 0.15,
        skip_gate=None,
        skip_thr: float | None = None,
        skip_thr_answer: float | None = None,
        device: str = "cuda",
    ):
        self.lm = lm
        self.lm.eval()
        self._tok = tokenizer
        self.T = int(T)
        self.halt_thr = halt_thr
        self.omega = float(omega)
        # Auto-detect native `lm.skip` (trained via `looper --skip-only`) if no external skip_gate is passed.
        self.skip_gate = skip_gate if skip_gate is not None else getattr(lm, "skip", None)
        self.skip_thr = skip_thr
        self.skip_thr_answer = skip_thr_answer
        self._device = device

        self._d_model = int(
            getattr(
                lm.backbone,
                "hidden_size",
                getattr(lm.backbone, "d_model", lm.base.config.hidden_size),
            )
        )
        layer_types = getattr(lm.backbone, "layer_types", None)
        if layer_types is None:
            layer_types = getattr(lm, "layer_types", ())
        self._n_linear = sum(1 for t in layer_types if "linear" in str(t).lower())
        self._stop_id, self._think_end_id = resolve_special_token_ids(tokenizer)

    @property
    def d_model(self) -> int:
        return self._d_model

    @property
    def state_feature_dim(self) -> int:
        return 4 * self._n_linear

    @property
    def device(self) -> str:
        return self._device

    @property
    def tokenizer(self):
        return self._tok

    @property
    def stop_token_id(self) -> int:
        return self._stop_id

    @property
    def think_end_token_id(self) -> int | None:
        return self._think_end_id

    def new_session(
        self,
        *,
        T: int | None = None,
        halt_thr: float | None = None,
        omega: float | None = None,
        skip_thr: float | None = None,
        skip_thr_answer: float | None = None,
        extra_caches: int = 1,
        **kwargs,
    ) -> BackendSession:
        from transformers.cache_utils import DynamicCache

        eff_T = self.T if T is None else int(T)
        n_caches = max(1, eff_T, int(extra_caches))
        caches = [DynamicCache(config=self.lm.base.model.config) for _ in range(n_caches)]
        return BackendSession(
            seq_len=0,
            cur_pos=-1,
            state={
                "caches": caches,
                "T": eff_T,
                "halt_thr": self.halt_thr if halt_thr is None else halt_thr,
                "omega": self.omega if omega is None else float(omega),
                "skip_thr": self.skip_thr if skip_thr is None else skip_thr,
                "skip_thr_answer": self.skip_thr_answer if skip_thr_answer is None else skip_thr_answer,
                "injector": _NavInjector(),
            },
        )

    @torch.no_grad()
    def step(
        self,
        session: BackendSession,
        token_ids: torch.Tensor,
        *,
        is_prefill: bool = False,
        in_think: bool = True,
    ) -> tuple[torch.Tensor, StepTelemetry]:
        st = session.state
        caches = st["caches"]
        T = st["T"]
        halt_thr = st["halt_thr"]
        omega = st["omega"]
        skip_thr = st["skip_thr"] if in_think else (
            st["skip_thr_answer"] if st["skip_thr_answer"] is not None else st["skip_thr"]
        )
        inj: _NavInjector = st["injector"]

        ids = token_ids.to(self._device)
        L = int(ids.shape[1])
        start_pos = session.cur_pos + 1
        pos2d = torch.arange(start_pos, start_pos + L, dtype=torch.long, device=self._device).unsqueeze(0)
        mask = torch.ones((1, session.seq_len + L), dtype=torch.long, device=self._device)
        prefill = bool(is_prefill or L > 1)

        lm = self.lm
        backbone = lm.backbone
        emb, kw = backbone.prepare_decode(ids, mask, pos2d, caches[0])
        cs, ce = lm.cfg.core_start, lm.cfg.core_end

        h = emb
        for il in range(cs):
            h = lm._layer(il, h, kw, cache=caches[0])
        anchor = h

        nav_vec, nav_w = (None, 0.0) if prefill else inj.consume()
        eff_T_preview = max(T, 2) if nav_vec is not None else T
        shared_gdn = bool(getattr(lm.cfg, "shared_gdn", False)) and eff_T_preview >= 2
        gdn_prev = snapshot_gdn_states(caches[0], cs, ce) if (shared_gdn and not prefill) else None

        for il in range(cs, ce):
            h = lm._layer(il, h, kw, cache=caches[0])
        m0 = h

        halt_prob: float | None = None
        step_norm: float | None = None
        skip_prob: float | None = None
        used_T = 1

        skipped_t1 = False
        if self.skip_gate is not None and not prefill:
            sp = torch.sigmoid(self.skip_gate(m0[:, -1], anchor[:, -1]))
            skip_prob = float(sp[0].item())
            if skip_thr is not None and T > 1 and nav_vec is None and skip_prob >= skip_thr:
                if shared_gdn:
                    # caches[0] already holds committed S_t^(0); only sync KV lengths!
                    sync_kv_only(caches, src_idx=0, dst_start=1, core_start=cs, core_end=ce)
                else:
                    sync_pass_caches(caches, src_idx=0, dst_start=1, core_start=cs, core_end=ce)
                skipped_t1 = True

        if (T <= 1 and nav_vec is None) or skipped_t1:
            out = m0
            coda_lora = bool(skipped_t1)
            used_T = 1
        else:
            eff_T = max(T, 2) if nav_vec is not None else T
            cfg, S = lm.cfg, lm.cfg.slots
            use_halt = halt_thr is not None and lm.halt is not None and not prefill and eff_T >= 2
            rem_as = cfg.t_max if (use_halt and cfg.use_rem) else None
            total = rem_as or eff_T

            ms = [m0]
            early_exited_p: int | None = None
            for p in range(1, eff_T):
                pi = min(p - 1, S - 1)
                ri = min(max(total - 1 - p, 0), S - 1)
                prev = ms[-1]
                if p == 1 and nav_vec is not None:
                    nv = nav_vec.to(device=prev.device, dtype=prev.dtype)
                    if nv.ndim == 2:
                        nv = nv[:, None, :]
                    elif nv.ndim == 1:
                        nv = nv[None, None, :]
                    nv = nv.expand_as(prev)
                    w = min(max(nav_w, 0.0), 1.0)
                    start = ((1.0 - w) * prev.float() + w * nv.float()).to(prev.dtype)
                else:
                    start = prev

                pass_cache = caches[p] if p < len(caches) else None
                if shared_gdn and not prefill and gdn_prev is not None and pass_cache is not None:
                    restore_gdn_states(pass_cache, gdn_prev, cs, ce)
                x = lm.entry(start, anchor, pi, ri)
                for k, il in enumerate(range(cs, ce)):
                    x = lm.mixers[k](x, start, pi, ri)
                    x = lm._layer(il, x, kw, pi=pi, ri=ri, cache=pass_cache)
                ms.append(x)

                if lm.halt is not None and not prefill and p == 1:
                    hp = torch.sigmoid(lm.halt(ms[1], ms[0], 0))
                    halt_prob = float(hp[0, -1].item())

                if use_halt and ids.shape[0] == 1 and p < eff_T - 1:
                    hp_p = float(torch.sigmoid(lm.halt(ms[p], ms[p - 1], pi))[0, -1].item())
                    if hp_p >= halt_thr:
                        if shared_gdn:
                            commit_gdn_b1(caches, p, cs, ce)
                            sync_kv_only(caches, src_idx=p, dst_start=p + 1, core_start=cs, core_end=ce)
                        else:
                            sync_pass_caches(caches, src_idx=p, dst_start=p + 1, core_start=cs, core_end=ce)
                        early_exited_p = p
                        break

            if len(ms) >= 2:
                sn = (ms[-1][:, -1].float() - ms[0][:, -1].float()).norm(dim=-1) / ms[-1][:, -1].float().norm(dim=-1).clamp_min(1e-6)
                step_norm = float(sn[0].item())

            exit_p = early_exited_p if early_exited_p is not None else (len(ms) - 1)
            if shared_gdn and early_exited_p is None:
                commit_gdn_b1(caches, exit_p, cs, ce)
            out = ms[exit_p]
            # Apply <think>-gated LoopCD readout nudge at the exact exit pass (never during prefill or post-</think>).
            if omega and not prefill and in_think and exit_p >= 1:
                out = loopcd(ms[exit_p], ms[exit_p - 1], omega)
            used_T = exit_p + 1
            coda_lora = True

        m_last = out
        for il in range(ce, backbone.n_layers):
            out = lm._layer(il, out, kw, coda=coda_lora, cache=caches[0])

        session.seq_len += L
        session.cur_pos = start_pos + L - 1

        logits = backbone.lm_head(backbone.final_norm(out[:, -1:]))[:, 0].float()
        ent, t1, margin = logit_uncertainty(logits)
        telem = StepTelemetry(
            anchor=anchor[:, -1].detach(),
            hidden=m_last[:, -1].detach(),
            m0=m0[:, -1].detach(),
            halt_prob=halt_prob,
            step_norm=step_norm,
            entropy=ent,
            top1_prob=t1,
            margin=margin,
            skip_prob=skip_prob,
            used_T=used_T,
        )
        return logits, telem

    def snapshot(self, session: BackendSession, store_device: str | None = "cpu") -> list[CacheSnapshot]:
        return snapshot_caches(session.state["caches"], store_device=store_device)

    def restore(
        self,
        session: BackendSession,
        snap_t0: list[CacheSnapshot],
        *,
        snap_t2: list[CacheSnapshot] | None = None,
        snap_t1: list[CacheSnapshot] | None = None,
        carry: CarryOverSpec | None = None,
        nav_vec: torch.Tensor | None = None,
    ) -> dict[str, float]:
        caches = session.state["caches"]
        inj: _NavInjector = session.state["injector"]
        stats: dict[str, float] = {}

        if carry is None or carry.kind in ("none", "hard") or snap_t2 is None:
            for c, s0 in zip(caches, snap_t0):
                restore_cache(c, s0)
            inj.reset()
            stats = {"mode": 0.0}
        elif carry.kind in ("gdn_blend", "gdn_pivot_delta", "gdn_detour_subtract", "gdn_plus_entry"):
            gdn_mode = {
                "gdn_blend": "blend",
                "gdn_pivot_delta": "pivot_delta",
                "gdn_detour_subtract": "detour_subtract",
                "gdn_plus_entry": "pivot_delta" if snap_t1 is not None else "blend",
            }[carry.kind]
            for pi, (c, s0, s2) in enumerate(zip(caches, snap_t0, snap_t2)):
                s1 = snap_t1[pi] if snap_t1 is not None else None
                st = apply_gdn_carryover(
                    c,
                    snap_t0=s0,
                    snap_t2=s2,
                    mode=gdn_mode,
                    alpha=carry.alpha,
                    beta=carry.beta,
                    snap_t1=s1,
                    layer_range=carry.layer_range,
                    norm_preserve=carry.norm_preserve,
                    conv_mode=carry.conv_mode,
                    per_head_alpha=carry.per_head_alpha,
                )
                if pi == 0:
                    stats.update(st)
        elif carry.kind == "asymmetric_pass":
            restore_cache(caches[0], snap_t0[0])
            for pi in range(1, len(caches)):
                st = apply_gdn_carryover(
                    caches[pi],
                    snap_t0=snap_t0[pi],
                    snap_t2=snap_t2[pi],
                    mode="blend",
                    alpha=carry.pass_alpha,
                    layer_range=carry.layer_range,
                    norm_preserve=carry.norm_preserve,
                    conv_mode=carry.conv_mode,
                    per_head_alpha=carry.per_head_alpha,
                )
                if pi == 1:
                    stats.update(st)
        elif carry.kind == "workspace_entry":
            for c, s0 in zip(caches, snap_t0):
                restore_cache(c, s0)
        else:
            raise ValueError(f"Unknown CarryOverSpec.kind: {carry.kind!r}")

        if carry is not None and carry.kind in ("workspace_entry", "gdn_plus_entry") and nav_vec is not None and carry.inject_steps > 0:
            inj.arm(nav_vec, carry)
            stats["entry_armed"] = 1.0
        else:
            inj.reset()

        session.seq_len = snap_t0[0].seq_len
        session.cur_pos = snap_t0[0].seq_len - 1
        return stats

    def extract_state_features(
        self,
        session: BackendSession,
        ref_snap: list[CacheSnapshot] | None,
        prev_state: Any | None,
    ) -> tuple[torch.Tensor, Any | None]:
        if self._n_linear == 0:
            return torch.empty(0, dtype=torch.float32), None
        ref0 = ref_snap[0] if ref_snap is not None else None
        return gdn_state_features(session.state["caches"][0], ref_t0=ref0, prev_step=prev_state)
