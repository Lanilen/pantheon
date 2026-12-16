"""Export a trained Pantheon + Delphi bundle to a single GGUF v3 sidecar (`general.architecture = "pantheon"`).

Zero external dependencies beyond `torch` + `safetensors` (standard GGUF v3 writer).
Compatible with Polaris `llama.cpp` branch `pantheon` (`--pantheon <file.gguf>`).

Usage:
    python -m pantheon.export_gguf \
        --bundle /path/to/bundle_shared_gdn_v2 \
        --out /path/to/qwen35-0.8b-pantheon-v2.gguf \
        --anchor-layer 7 --monitor-layer 15
"""
from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path
from typing import Any

import torch

from pantheon.engine import PantheonKit
from pantheon.model import Expert, PantheonMoE
from pantheon.thanatos import DEFAULT_THANATOS_PHRASES

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_ALIGN = 32

# GGUF metadata value types
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9

# GGML tensor types
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1


def _pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


class _GGUFWriter:
    """Minimal self-contained GGUF v3 writer (F32/F16 tensors + typed KV metadata)."""

    def __init__(self) -> None:
        self.kvs: list[tuple[str, int, Any]] = []
        self.tensors: list[tuple[str, tuple[int, ...], int, bytes]] = []

    def add_u32(self, k: str, v: int) -> None:
        self.kvs.append((k, GGUF_TYPE_UINT32, int(v)))

    def add_i32(self, k: str, v: int) -> None:
        self.kvs.append((k, GGUF_TYPE_INT32, int(v)))

    def add_f32(self, k: str, v: float) -> None:
        self.kvs.append((k, GGUF_TYPE_FLOAT32, float(v)))

    def add_bool(self, k: str, v: bool) -> None:
        self.kvs.append((k, GGUF_TYPE_BOOL, bool(v)))

    def add_str(self, k: str, v: str) -> None:
        self.kvs.append((k, GGUF_TYPE_STRING, str(v)))

    def add_i32_array(self, k: str, vals: list[int]) -> None:
        self.kvs.append((k, GGUF_TYPE_ARRAY, (GGUF_TYPE_INT32, [int(x) for x in vals])))

    def add_str_array(self, k: str, vals: list[str]) -> None:
        self.kvs.append((k, GGUF_TYPE_ARRAY, (GGUF_TYPE_STRING, [str(x) for x in vals])))

    def add_tensor(self, name: str, t: torch.Tensor, *, as_f16: bool = False) -> None:
        """Store tensor in GGML dimension order (ne[0] = innermost/fastest PyTorch dim)."""
        arr = t.detach().cpu().contiguous()
        if as_f16 and arr.ndim >= 2:
            arr = arr.to(torch.float16)
            gtype = GGML_TYPE_F16
        else:
            arr = arr.to(torch.float32)
            gtype = GGML_TYPE_F32
        # GGML stores dims reversed relative to PyTorch: (cols, rows, ...)
        ggml_dims = tuple(reversed(arr.shape))
        raw = arr.numpy().tobytes()
        self.tensors.append((name, ggml_dims, gtype, raw))

    def _encode_kv(self, k: str, vtype: int, val: Any) -> bytes:
        buf = bytearray(_pack_str(k))
        buf += struct.pack("<I", vtype)
        if vtype == GGUF_TYPE_UINT32:
            buf += struct.pack("<I", val)
        elif vtype == GGUF_TYPE_INT32:
            buf += struct.pack("<i", val)
        elif vtype == GGUF_TYPE_FLOAT32:
            buf += struct.pack("<f", val)
        elif vtype == GGUF_TYPE_BOOL:
            buf += struct.pack("<?", val)
        elif vtype == GGUF_TYPE_STRING:
            buf += _pack_str(val)
        elif vtype == GGUF_TYPE_ARRAY:
            elem_type, elems = val
            buf += struct.pack("<IQ", elem_type, len(elems))
            for e in elems:
                if elem_type == GGUF_TYPE_INT32:
                    buf += struct.pack("<i", e)
                elif elem_type == GGUF_TYPE_STRING:
                    buf += _pack_str(e)
                else:
                    raise ValueError(f"Unsupported array element type: {elem_type}")
        else:
            raise ValueError(f"Unsupported GGUF KV type: {vtype}")
        return bytes(buf)

    def write(self, path: str | Path) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        header = bytearray()
        header += GGUF_MAGIC
        header += struct.pack("<IQQ", GGUF_VERSION, len(self.tensors), len(self.kvs))
        for k, vt, val in self.kvs:
            header += self._encode_kv(k, vt, val)

        offset = 0
        offsets: list[int] = []
        for name, dims, gtype, raw in self.tensors:
            offsets.append(offset)
            header += _pack_str(name)
            header += struct.pack("<I", len(dims))
            for d in dims:
                header += struct.pack("<Q", int(d))
            header += struct.pack("<IQ", gtype, offset)
            aligned_len = ((len(raw) + GGUF_ALIGN - 1) // GGUF_ALIGN) * GGUF_ALIGN
            offset += aligned_len

        pad_hdr = (GGUF_ALIGN - (len(header) % GGUF_ALIGN)) % GGUF_ALIGN
        header += b"\x00" * pad_hdr

        with open(out, "wb") as f:
            f.write(header)
            for _, _, _, raw in self.tensors:
                f.write(raw)
                pad = (GGUF_ALIGN - (len(raw) % GGUF_ALIGN)) % GGUF_ALIGN
                if pad:
                    f.write(b"\x00" * pad)
        return out


def _add_expert_tensors(w: _GGUFWriter, prefix: str, exp: Expert) -> None:
    sd = exp.state_dict()
    for k, v in sd.items():
        w.add_tensor(f"{prefix}.{k}", v, as_f16=False)


def _add_moe_tensors(w: _GGUFWriter, prefix: str, moe: PantheonMoE) -> None:
    w.add_i32(f"pantheon.{prefix}.top_k", moe.top_k)
    w.add_f32(f"pantheon.{prefix}.residual_scale", moe.residual_scale)
    w.add_bool(f"pantheon.{prefix}.has_olympus", moe.shared_expert is not None)
    if moe.shared_expert is not None:
        w.add_i32(f"pantheon.{prefix}.olympus.bottleneck", moe.shared_expert.cfg.bottleneck)
        w.add_i32(f"pantheon.{prefix}.olympus.hidden", moe.shared_expert.cfg.hidden)
        _add_expert_tensors(w, f"{prefix}.olympus", moe.shared_expert)
    first_exp = next(iter(moe.experts.values()))
    w.add_i32(f"pantheon.{prefix}.expert.bottleneck", first_exp.cfg.bottleneck)
    w.add_i32(f"pantheon.{prefix}.expert.hidden", first_exp.cfg.hidden)
    w.add_tensor(f"{prefix}.router_norm", moe.router_norm)
    w.add_tensor(f"{prefix}.router.weight", moe.router.weight)
    w.add_tensor(f"{prefix}.router.bias", moe.router.bias)
    for name in moe.expert_names:
        _add_expert_tensors(w, f"{prefix}.expert.{name}", moe.experts[name])


DEFAULT_INFERENCE_DEFAULTS: dict[str, Any] = {
    "effort": "medium",
    "temp": 0.0,
    "rw_temp_mode": "step",
    "rw_temp_val": 0.4,
    "rw_temp_step_offset": 1,
    "rw_temp_cooloff_mult": 1.5,
    "rw_temp_cool_after_think": True,
    "code_splice_only": True,
    "code_strict_guard": True,
    "code_max_rewinds": 4,
    "code_rewind_alpha": 1.0,
    "thanatos": True,
    "thanatos.kmer_len": 16,
    "thanatos.window": 4096,
    "thanatos.kmer_repeats": 12,
    "thanatos.min_span": 48,
    "thanatos.sat_ratio": 0.30,
    "thanatos.max_escapes": 3,
    "thanatos.temp": 0.8,
    "thanatos.temp_tokens": 100,
    "thanatos.min_think_after_escape": 48,
}


def export_pantheon_gguf(
    bundle_dir: str | Path,
    out_path: str | Path,
    *,
    anchor_layer: int = 7,
    monitor_layer: int = 15,
    base_name: str = "Qwen3.5-0.8B",
    thanatos_phrases: list[str] | tuple[str, ...] | None = None,
    inference_defaults: dict[str, Any] | None = None,
) -> dict:
    """Pack a `PantheonKit` directory into a single GGUF v3 sidecar file."""
    kit = PantheonKit.load(bundle_dir, device="cpu")
    if kit.pre_model is None or not isinstance(kit.pre_model, PantheonMoE):
        raise ValueError("Bundle must contain a `strict_pre/` PantheonMoE directory")

    pre = kit.pre_model
    first_cfg = pre.shared_expert.cfg if pre.shared_expert is not None else next(iter(pre.experts.values())).cfg

    w = _GGUFWriter()
    w.add_str("general.architecture", "pantheon")
    w.add_str("general.name", f"Pantheon + Delphi sidecar for {base_name}")
    w.add_u32("pantheon.version", 1)
    w.add_i32("pantheon.d_model", first_cfg.d_model)
    w.add_i32("pantheon.gdn_dim", first_cfg.gdn_dim)
    w.add_i32("pantheon.scalar_dim", first_cfg.scalar_dim)
    w.add_i32("pantheon.max_depth_classes", first_cfg.max_depth_classes)
    w.add_i32("pantheon.anchor_layer", anchor_layer)
    w.add_i32("pantheon.monitor_layer", monitor_layer)
    w.add_i32("pantheon.min_unit_tokens", kit.min_unit_tokens)
    w.add_bool("pantheon.has_trained_depth", kit.has_trained_depth)
    w.add_str_array("pantheon.experts", list(pre.expert_names))

    # Default per-domain rewind limits (artemis/hephaestus Delphi-only by default)
    code_domains = {"artemis", "hephaestus"}
    w.add_i32_array("pantheon.domain_max_rewinds", [0 if n in code_domains else 8 for n in pre.expert_names])

    # Baked-in Thanatos doomloop escape phrases (escalating 1..N; overridable via CLI)
    phrases = list(thanatos_phrases) if thanatos_phrases else list(DEFAULT_THANATOS_PHRASES)
    w.add_str_array("pantheon.thanatos.phrases", phrases)

    # Optional baked-in inference defaults (`pantheon.default.*`; CLI flags always override)
    if inference_defaults:
        for k, v in inference_defaults.items():
            full_key = k if k.startswith("pantheon.default.") else f"pantheon.default.{k}"
            if isinstance(v, bool):
                w.add_bool(full_key, v)
            elif isinstance(v, int):
                w.add_i32(full_key, v)
            elif isinstance(v, float):
                w.add_f32(full_key, v)
            elif isinstance(v, str):
                w.add_str(full_key, v)
            else:
                raise TypeError(f"Unsupported inference_default value type for {k}: {type(v)}")

    _add_moe_tensors(w, "strict_pre", pre)

    w.add_bool("pantheon.has_onset", kit.onset_model is not None)
    if kit.onset_model is not None:
        assert isinstance(kit.onset_model, PantheonMoE)
        _add_moe_tensors(w, "onset", kit.onset_model)

    w.add_bool("pantheon.has_delphi", kit.done_model is not None)
    if kit.done_model is not None:
        w.add_i32("pantheon.delphi.bottleneck", kit.done_model.cfg.bottleneck)
        w.add_i32("pantheon.delphi.hidden", kit.done_model.cfg.hidden)
        p10s = [int(kit.domain_think_quantiles.get(n, {}).get("p10", 96)) for n in pre.expert_names]
        w.add_i32_array("pantheon.delphi.domain_p10", p10s)
        _add_expert_tensors(w, "delphi", kit.done_model)

    w.add_bool("pantheon.has_gdn_gates", kit.gdn_gates is not None)
    if kit.gdn_gates is not None:
        w.add_i32("pantheon.gdn_gates.n_layers", len(kit.gdn_gates.gdn_layer_indices))
        w.add_i32("pantheon.gdn_gates.n_heads", kit.gdn_gates.n_heads)
        w.add_i32_array("pantheon.gdn_gates.layer_indices", list(kit.gdn_gates.gdn_layer_indices))
        w.add_tensor("gdn_gates.alpha_logits", kit.gdn_gates.alpha_logits)

    saved = w.write(out_path)
    return {
        "out": str(saved),
        "bytes": saved.stat().st_size,
        "n_tensors": len(w.tensors),
        "n_kvs": len(w.kvs),
        "d_model": first_cfg.d_model,
        "gdn_dim": first_cfg.gdn_dim,
        "experts": list(pre.expert_names),
        "has_trained_depth": kit.has_trained_depth,
        "has_delphi": kit.done_model is not None,
        "has_gdn_gates": kit.gdn_gates is not None,
        "thanatos_phrases": phrases,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--anchor-layer", type=int, default=7)
    ap.add_argument("--monitor-layer", type=int, default=15)
    ap.add_argument("--base-name", default="Qwen3.5-0.8B")
    ap.add_argument(
        "--thanatos-phrase",
        action="append",
        default=None,
        help="Repeatable custom Thanatos escape phrase (defaults to built-in 3-stage escalating phrases)",
    )
    ap.add_argument(
        "--bake-defaults",
        action="store_true",
        help="Bake recommended pantheon.default.* inference defaults (effort, temp=0, rw_temp step, code guards, Thanatos) into the GGUF",
    )
    a = ap.parse_args()
    info = export_pantheon_gguf(
        a.bundle,
        a.out,
        anchor_layer=a.anchor_layer,
        monitor_layer=a.monitor_layer,
        base_name=a.base_name,
        thanatos_phrases=a.thanatos_phrase,
        inference_defaults=DEFAULT_INFERENCE_DEFAULTS if a.bake_defaults else None,
    )
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
