"""Cache snapshot, exact rewind, recurrent fast-weight surgery, and state-dynamics features.

Handles both:
  1. Pure-KV HuggingFace `DynamicCache` (Llama, Qwen3, Gemma, Mistral, DeepSeek, etc.):
     - Full-attention KV layers are truncated in-place back to `snap.seq_len` (zero copy at snapshot).
     - `gdn_state_features()` returns a clean 0-length float32 tensor.
  2. Hybrid KV + Linear-Attention / Gated DeltaNet `DynamicCache` (e.g. Qwen3.5):
     - Full-attention KV layers truncate to `snap.seq_len`.
     - Linear-attention `conv_states` and `recurrent_states` are cloned on snapshot and restored
       in-place (`copy_`) on rewind, with optional norm-preserved per-head fast-weight blending.
     - `gdn_state_features()` extracts 4 dynamics scalars per linear-attention layer.
"""
from __future__ import annotations

import dataclasses
from typing import Iterable

import torch


def is_linear_layer(layer) -> bool:
    return hasattr(layer, "recurrent_states") and hasattr(layer, "conv_states")


def is_kv_layer(layer) -> bool:
    return hasattr(layer, "keys") and hasattr(layer, "values") and not is_linear_layer(layer)


def count_linear_layers(cache) -> int:
    """Count how many linear-attention / GDN layers exist in a `DynamicCache`."""
    return sum(1 for layer in getattr(cache, "layers", ()) if is_linear_layer(layer))


@dataclasses.dataclass
class CacheSnapshot:
    """Point-in-time snapshot of a KV or hybrid KV+GDN cache at sequence length `seq_len`."""

    seq_len: int
    conv_states: dict[int, dict[int, torch.Tensor]] = dataclasses.field(default_factory=dict)
    recurrent_states: dict[int, dict[int, torch.Tensor]] = dataclasses.field(default_factory=dict)
    has_previous_state: dict[int, dict[int, bool]] = dataclasses.field(default_factory=dict)

    def n_bytes(self) -> int:
        total = 0
        for d in (self.conv_states, self.recurrent_states):
            for per_state in d.values():
                for t in per_state.values():
                    total += t.numel() * t.element_size()
        return total

    def to(self, device: torch.device | str) -> "CacheSnapshot":
        return CacheSnapshot(
            seq_len=self.seq_len,
            conv_states={
                il: {si: t.to(device) for si, t in st.items()}
                for il, st in self.conv_states.items()
            },
            recurrent_states={
                il: {si: t.to(device) for si, t in st.items()}
                for il, st in self.recurrent_states.items()
            },
            has_previous_state={il: dict(st) for il, st in self.has_previous_state.items()},
        )


def cache_seq_len(cache) -> int:
    """Current KV sequence length from a transformers `DynamicCache` (v4 or v5 layout)."""
    for layer in getattr(cache, "layers", ()):
        if is_kv_layer(layer) and getattr(layer, "is_initialized", True) and layer.keys is not None:
            if layer.keys.numel() > 0:
                return int(layer.keys.shape[-2])
    if hasattr(cache, "key_cache") and cache.key_cache:
        for k in cache.key_cache:
            if k is not None and k.numel() > 0:
                return int(k.shape[-2])
    if hasattr(cache, "get_seq_length"):
        return int(cache.get_seq_length())
    return 0


def snapshot_cache(cache, store_device: torch.device | str | None = None) -> CacheSnapshot:
    """Snapshot recurrent/conv states (if any) and record full-attention KV length.

    Full-attention KV tensors are NOT copied: truncating them back to `seq_len` on restore is exact.
    """
    seq_len = cache_seq_len(cache)
    conv_states: dict[int, dict[int, torch.Tensor]] = {}
    recurrent_states: dict[int, dict[int, torch.Tensor]] = {}
    has_prev: dict[int, dict[int, bool]] = {}

    for il, layer in enumerate(getattr(cache, "layers", ())):
        if not is_linear_layer(layer):
            continue
        c_map: dict[int, torch.Tensor] = {}
        r_map: dict[int, torch.Tensor] = {}
        p_map: dict[int, bool] = {}
        for si in range(getattr(layer, "number_of_states", 1)):
            if layer.is_conv_states_initialized.get(si) and layer.conv_states.get(si) is not None:
                t = layer.conv_states[si].detach()
                c_map[si] = t.to(store_device, copy=True) if store_device is not None else t.clone()
            if layer.is_recurrent_states_initialized.get(si) and layer.recurrent_states.get(si) is not None:
                t = layer.recurrent_states[si].detach()
                r_map[si] = t.to(store_device, copy=True) if store_device is not None else t.clone()
            p_map[si] = bool(layer.has_previous_state.get(si, False))
        if c_map:
            conv_states[il] = c_map
        if r_map:
            recurrent_states[il] = r_map
        if p_map:
            has_prev[il] = p_map

    return CacheSnapshot(
        seq_len=seq_len,
        conv_states=conv_states,
        recurrent_states=recurrent_states,
        has_previous_state=has_prev,
    )


def restore_cache(cache, snap: CacheSnapshot, restore_kv: bool = True, restore_gdn: bool = True) -> None:
    """Restore a pure-KV or hybrid `DynamicCache` back to `snap` (exact bit-identical hard rewind)."""
    layers = getattr(cache, "layers", None)
    if layers is not None:
        for il, layer in enumerate(layers):
            if restore_kv and is_kv_layer(layer):
                if getattr(layer, "is_initialized", True) and layer.keys is not None and layer.keys.numel() > 0:
                    cur_len = layer.keys.shape[-2]
                    if snap.seq_len > cur_len:
                        raise ValueError(f"Cannot rewind layer {il} from len {cur_len} to future len {snap.seq_len}")
                    if snap.seq_len < cur_len:
                        layer.keys = layer.keys[..., : snap.seq_len, :].contiguous()
                        layer.values = layer.values[..., : snap.seq_len, :].contiguous()
            elif restore_gdn and is_linear_layer(layer):
                for si, src in snap.conv_states.get(il, {}).items():
                    dst = layer.conv_states.get(si)
                    if dst is not None and dst.shape == src.shape:
                        dst.copy_(src.to(device=dst.device, dtype=dst.dtype))
                    else:
                        dev = dst.device if dst is not None else src.device
                        layer.conv_states[si] = src.to(device=dev, copy=True)
                        layer.is_conv_states_initialized[si] = True
                for si, src in snap.recurrent_states.get(il, {}).items():
                    dst = layer.recurrent_states.get(si)
                    if dst is not None and dst.shape == src.shape:
                        dst.copy_(src.to(device=dst.device, dtype=dst.dtype))
                    else:
                        dev = dst.device if dst is not None else src.device
                        layer.recurrent_states[si] = src.to(device=dev, copy=True)
                        layer.is_recurrent_states_initialized[si] = True
                for si, flag in snap.has_previous_state.get(il, {}).items():
                    layer.has_previous_state[si] = flag
        return

    # Fallback for transformers v4 `DynamicCache` (`key_cache` / `value_cache` lists)
    if restore_kv and hasattr(cache, "crop"):
        cache.crop(snap.seq_len)
    elif restore_kv and hasattr(cache, "key_cache"):
        for il in range(len(cache.key_cache)):
            if cache.key_cache[il] is not None and cache.key_cache[il].shape[-2] > snap.seq_len:
                cache.key_cache[il] = cache.key_cache[il][..., : snap.seq_len, :].contiguous()
                cache.value_cache[il] = cache.value_cache[il][..., : snap.seq_len, :].contiguous()


def snapshot_caches(caches: Iterable, store_device: torch.device | str | None = None) -> list[CacheSnapshot]:
    return [snapshot_cache(c, store_device=store_device) for c in caches]


def restore_caches(caches: Iterable, snaps: list[CacheSnapshot], **kw) -> None:
    for c, s in zip(caches, snaps):
        restore_cache(c, s, **kw)


def apply_gdn_carryover(
    cache,
    snap_t0: CacheSnapshot,
    snap_t2: CacheSnapshot,
    mode: str = "blend",
    alpha: float = 0.85,
    beta: float = 0.0,
    snap_t1: CacheSnapshot | None = None,
    layer_range: tuple[int, int] | None = None,
    norm_preserve: bool = True,
    conv_mode: str = "hard",
    per_head_alpha: dict[int, torch.Tensor] | None = None,
) -> dict[str, float]:
    """Rewind `cache` to `snap_t0` while applying optional recurrent fast-weight surgery.

    On pure-KV caches (0 linear-attention layers), this cleanly degenerates to an exact
    hard KV truncation back to `snap_t0.seq_len`.
    """
    restore_cache(cache, snap_t0, restore_kv=True, restore_gdn=True)
    if mode in ("none", "hard") or (alpha == 0.0 and beta == 0.0):
        return {"layers_modified": 0.0, "mean_rel_shift": 0.0, "mean_norm_ratio": 1.0}

    layers = getattr(cache, "layers", ())
    lo, hi = layer_range if layer_range is not None else (0, len(layers))
    rel_shifts: list[float] = []
    norm_ratios: list[float] = []
    modified = 0

    for il, layer in enumerate(layers):
        if not is_linear_layer(layer) or not (lo <= il < hi):
            continue
        r0_map = snap_t0.recurrent_states.get(il, {})
        r2_map = snap_t2.recurrent_states.get(il, {})
        r1_map = snap_t1.recurrent_states.get(il, {}) if snap_t1 is not None else {}

        for si, s0_src in r0_map.items():
            dst = layer.recurrent_states.get(si)
            s2_src = r2_map.get(si)
            if dst is None or s2_src is None:
                continue
            dev, dt = dst.device, dst.dtype
            s0 = s0_src.to(device=dev, dtype=torch.float32)
            s2 = s2_src.to(device=dev, dtype=torch.float32)

            if mode == "blend":
                if per_head_alpha is not None and il in per_head_alpha:
                    a_h = per_head_alpha[il].to(device=dev, dtype=torch.float32).view(1, -1, 1, 1)
                    s_new = (1.0 - a_h) * s0 + a_h * s2
                else:
                    s_new = (1.0 - alpha) * s0 + alpha * s2
            elif mode == "pivot_delta":
                if si not in r1_map:
                    raise ValueError(f"mode='pivot_delta' requires snap_t1 for layer {il} state {si}")
                s1 = r1_map[si].to(device=dev, dtype=torch.float32)
                s_new = s0 + alpha * (s2 - s1) - beta * (s1 - s0)
            elif mode == "detour_subtract":
                s_new = s0 - beta * (s2 - s0)
            else:
                raise ValueError(f"Unknown carryover mode: {mode!r}")

            orig_norm = s0.flatten(-2).norm(dim=-1, keepdim=True).unsqueeze(-1)
            new_norm = s_new.flatten(-2).norm(dim=-1, keepdim=True).unsqueeze(-1)
            raw_ratio = (new_norm / orig_norm.clamp_min(1e-6)).mean().item()
            if norm_preserve:
                scale = orig_norm / new_norm.clamp_min(1e-6)
                scale = torch.where(orig_norm > 1e-6, scale, torch.ones_like(scale))
                s_new = s_new * scale

            rel = ((s_new - s0).flatten(-2).norm(dim=-1) / orig_norm.squeeze(-1).squeeze(-1).clamp_min(1e-6)).mean().item()
            rel_shifts.append(rel)
            norm_ratios.append(raw_ratio)
            dst.copy_(s_new.to(dtype=dt))
            modified += 1

        if conv_mode == "blend":
            c0_map = snap_t0.conv_states.get(il, {})
            c2_map = snap_t2.conv_states.get(il, {})
            for si, c0_src in c0_map.items():
                dst = layer.conv_states.get(si)
                c2_src = c2_map.get(si)
                if dst is None or c2_src is None:
                    continue
                c0 = c0_src.to(device=dst.device, dtype=torch.float32)
                c2 = c2_src.to(device=dst.device, dtype=torch.float32)
                dst.copy_(((1.0 - alpha) * c0 + alpha * c2).to(dtype=dst.dtype))

    return {
        "layers_modified": float(modified),
        "mean_rel_shift": sum(rel_shifts) / max(1, len(rel_shifts)),
        "mean_norm_ratio": sum(norm_ratios) / max(1, len(norm_ratios)),
    }


@torch.no_grad()
def gdn_state_features(
    cache,
    ref_t0: CacheSnapshot | None = None,
    prev_step: dict[int, torch.Tensor] | None = None,
    batch_idx: int = 0,
) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
    """Extract compact per-layer linear-attention dynamics (`4 * N_linear` floats).

    Returns an empty `(0,)` float32 tensor on pure-KV caches.
    """
    vals: list[float] = []
    curr_map: dict[int, torch.Tensor] = {}
    device = None

    for il, layer in enumerate(getattr(cache, "layers", ())):
        if not is_linear_layer(layer):
            continue
        st = layer.recurrent_states.get(0)
        if st is None:
            vals.extend([0.0, 0.0, 0.0, 0.0])
            continue
        device = st.device
        s = st[batch_idx].detach().float()
        s_flat = s.reshape(-1)
        s_norm = s_flat.norm().clamp_min(1e-6)
        log_norm = torch.log1p(s_norm).item()

        drift = 0.0
        rot = 0.0
        if ref_t0 is not None and il in ref_t0.recurrent_states and 0 in ref_t0.recurrent_states[il]:
            s0 = ref_t0.recurrent_states[il][0][batch_idx].to(device=device, dtype=torch.float32).reshape(-1)
            s0_norm = s0.norm().clamp_min(1e-6)
            drift = ((s_flat - s0).norm() / s0_norm).item()
            cos = (torch.dot(s_flat, s0) / (s_norm * s0_norm)).clamp(-1.0, 1.0).item()
            rot = 1.0 - cos

        shock = 0.0
        if prev_step is not None and il in prev_step:
            sp = prev_step[il].to(device=device, dtype=torch.float32).reshape(-1)
            shock = ((s_flat - sp).norm() / s_norm).item()

        vals.extend([log_norm, drift, rot, shock])
        curr_map[il] = s.clone()

    feat = torch.tensor(vals, dtype=torch.float32, device=device or "cpu")
    return feat, curr_map
