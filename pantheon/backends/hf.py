"""Drop-in HuggingFace `AutoModelForCausalLM` backend for Pantheon.

Works out of the box on BOTH:
  - Pure-KV transformers (Llama, Qwen3, Gemma, Mistral, DeepSeek-R1-Distill, etc.)
  - Hybrid KV + Linear-Attention / GDN models (Qwen3.5-0.8B / 4B / 9B / 27B)

How it hooks into any HF causal LM without modifying model code:
  - Registers two lightweight forward hooks on `model.model.layers[anchor_layer]` (for the
    prompt-routing anchor, default ~1/3 depth) and `model.model.layers[monitor_layer]` (for
    the monitored reasoning state `h_t`, default ~2/3 depth).
  - Automatically inspects the model's `DynamicCache` layer types to detect whether linear
    attention / GDN states exist (`state_feature_dim = 4 * N_linear` or `0` for pure KV).
"""
from __future__ import annotations

import inspect
from typing import Any

import torch

from pantheon.backends.base import BackendSession, ModelBackend, logit_uncertainty, resolve_special_token_ids
from pantheon.cache import (
    CacheSnapshot,
    apply_gdn_carryover,
    gdn_state_features,
    restore_cache,
    snapshot_cache,
)
from pantheon.types import CarryOverSpec, StepTelemetry


def _find_decoder_layers(model) -> torch.nn.ModuleList:
    """Locate the transformer block list across common HF CausalLM layouts."""
    candidates = [
        ("model", "layers"),
        ("model", "language_model", "layers"),
        ("transformer", "h"),
        ("gpt_neox", "layers"),
    ]
    for path in candidates:
        obj = model
        for attr in path:
            obj = getattr(obj, attr, None)
            if obj is None:
                break
        if obj is not None and hasattr(obj, "__len__") and len(obj) > 0:
            return obj
    raise AttributeError(
        f"Could not locate decoder layers on {type(model).__name__}. "
        "Pass `layers=` explicitly to `HFBackend(...)`."
    )


def _extract_text_config(model):
    cfg = getattr(model, "config", None)
    if cfg is not None and hasattr(cfg, "text_config") and cfg.text_config is not None:
        return cfg.text_config
    return cfg


def _count_linear_layers(cfg, layers=None) -> int:
    layer_types = getattr(cfg, "layer_types", None)
    if layer_types:
        return sum(1 for t in layer_types if "linear" in str(t).lower() or "mamba" in str(t).lower())
    if layers is not None:
        found = sum(1 for l in layers if hasattr(l, "linear_attn") or hasattr(l, "mamba"))
        if found > 0:
            return found
    return 0


class HFBackend(ModelBackend):
    """Plug-and-play Pantheon backend for any HuggingFace `AutoModelForCausalLM`."""

    def __init__(
        self,
        model,
        tokenizer,
        *,
        anchor_layer: int | None = None,
        monitor_layer: int | None = None,
        layers: torch.nn.ModuleList | None = None,
        device: str | None = None,
        stop_token_id: int | None = None,
        think_end_token_id: int | None = None,
    ):
        self.model = model
        self._tok = tokenizer
        self.model.eval()

        self._layers = layers if layers is not None else _find_decoder_layers(model)
        self.n_layers = len(self._layers)
        self.anchor_layer = anchor_layer if anchor_layer is not None else max(0, (self.n_layers // 3) - 1)
        self.monitor_layer = monitor_layer if monitor_layer is not None else max(0, (2 * self.n_layers // 3) - 1)

        text_cfg = _extract_text_config(model)
        self._text_cfg = text_cfg
        self._d_model = int(getattr(text_cfg, "hidden_size", getattr(text_cfg, "d_model", 0)))
        if self._d_model <= 0:
            raise ValueError("Could not infer `d_model` from model.config; check model config.")
        self._n_linear = _count_linear_layers(text_cfg, self._layers)
        self._device = device or str(next(model.parameters()).device)

        fwd_params = inspect.signature(model.forward).parameters
        self._cache_kwarg = "cache" if "cache" in fwd_params else "past_key_values"
        self._supports_logits_to_keep = "logits_to_keep" in fwd_params

        auto_stop, auto_think_end = resolve_special_token_ids(tokenizer)
        self._stop_id = int(stop_token_id) if stop_token_id is not None else auto_stop
        self._think_end_id = think_end_token_id if think_end_token_id is not None else auto_think_end

    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: str,
        *,
        dtype: torch.dtype = torch.bfloat16,
        device: str = "cuda",
        anchor_layer: int | None = None,
        monitor_layer: int | None = None,
        **hf_kwargs,
    ) -> "HFBackend":
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(model_name_or_path)
        try:
            model = AutoModelForCausalLM.from_pretrained(model_name_or_path, dtype=dtype, **hf_kwargs).to(device)
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(model_name_or_path, torch_dtype=dtype, **hf_kwargs).to(device)
        return cls(model, tok, anchor_layer=anchor_layer, monitor_layer=monitor_layer, device=device)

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

    def new_session(self, **kwargs) -> BackendSession:
        from transformers.cache_utils import DynamicCache

        try:
            cache = DynamicCache(config=self._text_cfg)
        except TypeError:
            cache = DynamicCache()
        return BackendSession(seq_len=0, cur_pos=-1, state={"cache": cache})

    @torch.no_grad()
    def step(
        self,
        session: BackendSession,
        token_ids: torch.Tensor,
        *,
        is_prefill: bool = False,
        in_think: bool = True,
    ) -> tuple[torch.Tensor, StepTelemetry]:
        L = int(token_ids.shape[1])
        cache = session.state["cache"]
        token_ids = token_ids.to(self._device)

        start_pos = session.cur_pos + 1
        pos_ids = torch.arange(start_pos, start_pos + L, dtype=torch.long, device=self._device).unsqueeze(0)
        attn_mask = torch.ones((1, session.seq_len + L), dtype=torch.long, device=self._device)

        captured: dict[str, torch.Tensor] = {}

        def _make_hook(key: str):
            def _hook(_mod, _inp, out):
                h = out[0] if isinstance(out, tuple) else out
                captured[key] = h[:, -1].detach()
            return _hook

        h_anchor = self._layers[self.anchor_layer].register_forward_hook(_make_hook("anchor"))
        h_monitor = self._layers[self.monitor_layer].register_forward_hook(_make_hook("hidden"))
        fwd_kw: dict[str, Any] = {
            "input_ids": token_ids,
            "attention_mask": attn_mask,
            "position_ids": pos_ids,
            self._cache_kwarg: cache,
            "use_cache": True,
            "return_dict": True,
        }
        if self._supports_logits_to_keep:
            fwd_kw["logits_to_keep"] = 1
        try:
            out = self.model(**fwd_kw)
        finally:
            h_anchor.remove()
            h_monitor.remove()

        session.seq_len += L
        session.cur_pos = start_pos + L - 1
        if hasattr(out, "past_key_values") and out.past_key_values is not None:
            session.state["cache"] = out.past_key_values

        logits = out.logits[:, -1].float()
        ent, t1, margin = logit_uncertainty(logits)
        telem = StepTelemetry(
            anchor=captured["anchor"],
            hidden=captured["hidden"],
            entropy=ent,
            top1_prob=t1,
            margin=margin,
            used_T=1,
        )
        return logits, telem

    def snapshot(self, session: BackendSession, store_device: str | None = "cpu") -> CacheSnapshot:
        return snapshot_cache(session.state["cache"], store_device=store_device)

    def restore(
        self,
        session: BackendSession,
        snap_t0: CacheSnapshot,
        *,
        snap_t2: CacheSnapshot | None = None,
        snap_t1: CacheSnapshot | None = None,
        carry: CarryOverSpec | None = None,
        nav_vec: torch.Tensor | None = None,
    ) -> dict[str, float]:
        cache = session.state["cache"]
        if carry is None or carry.kind in ("none", "hard", "workspace_entry") or snap_t2 is None:
            restore_cache(cache, snap_t0)
            stats = {"mode": 0.0}
        else:
            gdn_mode = {
                "gdn_blend": "blend",
                "gdn_pivot_delta": "pivot_delta",
                "gdn_detour_subtract": "detour_subtract",
                "gdn_plus_entry": "pivot_delta" if snap_t1 is not None else "blend",
            }.get(carry.kind, "blend")
            stats = apply_gdn_carryover(
                cache,
                snap_t0=snap_t0,
                snap_t2=snap_t2,
                mode=gdn_mode,
                alpha=carry.alpha,
                beta=carry.beta,
                snap_t1=snap_t1,
                layer_range=carry.layer_range,
                norm_preserve=carry.norm_preserve,
                conv_mode=carry.conv_mode,
                per_head_alpha=carry.per_head_alpha,
            )
        session.seq_len = snap_t0.seq_len
        session.cur_pos = snap_t0.seq_len - 1
        return stats

    def extract_state_features(
        self,
        session: BackendSession,
        ref_snap: CacheSnapshot | None,
        prev_state: Any | None,
    ) -> tuple[torch.Tensor, Any | None]:
        if self._n_linear == 0:
            return torch.empty(0, dtype=torch.float32), None
        return gdn_state_features(session.state["cache"], ref_t0=ref_snap, prev_step=prev_state)
