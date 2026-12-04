"""Abstract `ModelBackend` protocol that decouples Pantheon from any specific LLM architecture.

To plug a brand-new model into Pantheon (PyTorch, HuggingFace, Mamba/SSM, llama.cpp wrapper,
or custom recurrent-depth architecture), subclass `ModelBackend` and implement the 6 core methods:
  1. `d_model`, `state_feature_dim`, `tokenizer`, `stop_token_id`, `think_end_token_id`
  2. `new_session(**kwargs)`
  3. `step(session, token_ids, is_prefill=...) -> (logits, StepTelemetry)`
  4. `snapshot(session, store_device=...) -> Any`
  5. `restore(session, snap_t0, snap_t2=..., snap_t1=..., carry=..., nav_vec=...) -> dict`
  6. `extract_state_features(session, ref_snap, prev_state) -> (Tensor, Any)`
"""
from __future__ import annotations

import abc
import dataclasses
from typing import Any

import torch
import torch.nn.functional as F

from pantheon.types import CarryOverSpec, StepTelemetry


def logit_uncertainty(logits: torch.Tensor) -> tuple[float, float, float]:
    """Compute `(entropy, top1_prob, top1_minus_top2_margin)` for item 0 of `(B, V)` logits."""
    lg = logits[0].float()
    log_p = F.log_softmax(lg, dim=-1)
    p = log_p.exp()
    ent = -(p * log_p).sum().item()
    top2 = p.topk(min(2, p.shape[-1])).values
    t1 = float(top2[0].item())
    margin = float((top2[0] - top2[1]).item()) if top2.shape[-1] >= 2 else t1
    return float(ent), t1, margin


def resolve_special_token_ids(tok) -> tuple[int, int | None]:
    """Best-effort resolution of `(stop_token_id, think_end_token_id)` for any HF-like tokenizer."""
    stop_id = getattr(tok, "eos_token_id", None)
    if isinstance(stop_id, (list, tuple)):
        stop_id = int(stop_id[0])
    if stop_id is None:
        for cand in ("<|im_end|>", "<|eot_id|>", "</s>", "<|endoftext|>"):
            tid = tok.convert_tokens_to_ids(cand) if hasattr(tok, "convert_tokens_to_ids") else None
            if isinstance(tid, int) and tid >= 0:
                stop_id = tid
                break
    if stop_id is None:
        stop_id = 0

    think_end_id: int | None = None
    for cand in ("</think>", "<|/think|>"):
        tid = tok.convert_tokens_to_ids(cand) if hasattr(tok, "convert_tokens_to_ids") else None
        if isinstance(tid, int) and tid >= 0 and tid != getattr(tok, "unk_token_id", -1):
            think_end_id = int(tid)
            break
    if think_end_id is None and hasattr(tok, "encode"):
        ids = tok.encode("</think>", add_special_tokens=False)
        if len(ids) == 1:
            think_end_id = int(ids[0])
    return int(stop_id), think_end_id


@dataclasses.dataclass
class BackendSession:
    """Per-sequence mutable execution state owned by a `ModelBackend`."""

    seq_len: int = 0
    cur_pos: int = -1
    state: Any = None


class ModelBackend(abc.ABC):
    """Minimal model-agnostic adapter interface required by Pantheon engine & harvester."""

    @property
    @abc.abstractmethod
    def d_model(self) -> int:
        """Hidden dimension of the monitored `anchor` and `hidden` tensors."""

    @property
    def state_feature_dim(self) -> int:
        """Dimension of `extract_state_features()` output (0 for pure-KV transformers)."""
        return 0

    @property
    @abc.abstractmethod
    def device(self) -> str:
        """Torch device string where model tensors live (e.g. 'cuda', 'cpu')."""

    @property
    @abc.abstractmethod
    def tokenizer(self):
        """Tokenizer supporting `.decode([id], skip_special_tokens=False)` and `.encode(...)`."""

    @property
    @abc.abstractmethod
    def stop_token_id(self) -> int:
        """EOS / stop token ID terminating generation."""

    @property
    def think_end_token_id(self) -> int | None:
        """Optional `</think>` token ID (enables thinking-effort convergence closure)."""
        return None

    def encode_prompt(
        self,
        prompt: str,
        *,
        thinking: bool = True,
        messages: list[dict] | None = None,
    ) -> list[int]:
        """Format a prompt (or chat messages) into input token IDs."""
        tok = self.tokenizer
        msgs = messages or [{"role": "user", "content": prompt}]
        if hasattr(tok, "apply_chat_template") and getattr(tok, "chat_template", None):
            try:
                out = tok.apply_chat_template(
                    msgs,
                    add_generation_prompt=True,
                    enable_thinking=thinking,
                    tokenize=True,
                )
            except TypeError:
                out = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True)
            return list(out["input_ids"] if hasattr(out, "keys") else out)
        return list(tok.encode(prompt, add_special_tokens=True))

    def decode_token(self, token_id: int) -> str:
        return self.tokenizer.decode([token_id], skip_special_tokens=False)

    def encode_text(self, text: str) -> list[int]:
        return list(self.tokenizer.encode(text, add_special_tokens=False))

    @abc.abstractmethod
    def new_session(self, **kwargs) -> BackendSession:
        """Initialize a fresh per-sequence KV/recurrent cache session."""

    @abc.abstractmethod
    def step(
        self,
        session: BackendSession,
        token_ids: torch.Tensor,
        *,
        is_prefill: bool = False,
        in_think: bool = True,
    ) -> tuple[torch.Tensor, StepTelemetry]:
        """Advance the model by `token_ids` of shape `(1, L)` and return `(logits [1, V], StepTelemetry)`."""

    @abc.abstractmethod
    def snapshot(self, session: BackendSession, store_device: str | None = "cpu") -> Any:
        """Capture a lightweight rewindable snapshot of the current session state."""

    @abc.abstractmethod
    def restore(
        self,
        session: BackendSession,
        snap_t0: Any,
        *,
        snap_t2: Any = None,
        snap_t1: Any = None,
        carry: CarryOverSpec | None = None,
        nav_vec: torch.Tensor | None = None,
    ) -> dict[str, float]:
        """Rewind `session` back to `snap_t0`, optionally applying latent carry-over from `snap_t2`."""

    def extract_state_features(
        self,
        session: BackendSession,
        ref_snap: Any | None,
        prev_state: Any | None,
    ) -> tuple[torch.Tensor, Any | None]:
        """Extract optional recurrent/cache dynamics features (`(state_feature_dim,)` float32).

        Pure-KV backends inherit this default no-op returning an empty `(0,)` tensor.
        """
        return torch.empty(0, dtype=torch.float32), None
