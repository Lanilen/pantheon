"""Minimal ~40-line template showing how to plug ANY custom model architecture into Pantheon."""
from __future__ import annotations

import torch

from pantheon import (
    BackendSession,
    CarryOverSpec,
    Expert,
    ExpertConfig,
    GenerationConfig,
    ModelBackend,
    PantheonSupervisor,
    StepTelemetry,
    generate,
)
from pantheon.backends.base import logit_uncertainty


class ToyTokenizer:
    """Minimal tokenizer stub for demonstration."""

    vocab = ["<eos>", "</think>", "Step ", "1.\n", "Wait, ", "no, ", "fix ", "x=42.\n", "Answer: ", "42"]

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [2, 3]

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        return "".join(self.vocab[i % len(self.vocab)] for i in ids)


class CustomModelBackend(ModelBackend):
    """Template `ModelBackend` — replace the 4 body methods with calls into your own engine."""

    def __init__(self, d_model: int = 64, vocab_size: int = 10, device: str = "cpu"):
        self._d = d_model
        self._v = vocab_size
        self._device = device
        self._tok = ToyTokenizer()

    @property
    def d_model(self) -> int:
        return self._d

    @property
    def device(self) -> str:
        return self._device

    @property
    def tokenizer(self):
        return self._tok

    @property
    def stop_token_id(self) -> int:
        return 0

    @property
    def think_end_token_id(self) -> int:
        return 1

    def new_session(self, **kwargs) -> BackendSession:
        # Store your model's KV cache / recurrent state in `session.state`.
        return BackendSession(seq_len=0, cur_pos=-1, state={"history": []})

    def step(self, session: BackendSession, token_ids: torch.Tensor, *, is_prefill: bool = False, in_think: bool = True):
        L = int(token_ids.shape[1])
        session.state["history"].extend(token_ids[0].tolist())
        session.seq_len += L
        session.cur_pos += L

        # Emit logits (1, V) and StepTelemetry(anchor=(1, d), hidden=(1, d), ...).
        logits = torch.zeros((1, self._v), device=self._device)
        next_tok = min(session.seq_len, self._v - 1) if session.seq_len < 12 else 0
        logits[0, next_tok] = 5.0
        h = torch.randn((1, self._d), device=self._device)
        ent, t1, margin = logit_uncertainty(logits)
        return logits, StepTelemetry(anchor=h, hidden=h, entropy=ent, top1_prob=t1, margin=margin)

    def snapshot(self, session: BackendSession, store_device: str | None = "cpu"):
        return {"seq_len": session.seq_len, "cur_pos": session.cur_pos, "history": list(session.state["history"])}

    def restore(self, session: BackendSession, snap_t0, *, snap_t2=None, snap_t1=None, carry=None, nav_vec=None):
        session.seq_len = snap_t0["seq_len"]
        session.cur_pos = snap_t0["cur_pos"]
        session.state["history"] = list(snap_t0["history"])
        return {"restored": 1.0}


if __name__ == "__main__":
    backend = CustomModelBackend()
    sup_model = Expert(ExpertConfig(d_model=backend.d_model, gdn_dim=0, bottleneck=16, hidden=16))
    sup = PantheonSupervisor(sup_model, threshold=0.99, device="cpu")
    res = generate(backend, "hello", GenerationConfig(max_new=16), carry=CarryOverSpec(kind="hard"), supervisor=sup)
    print("Generated:", repr(res.final_text), "| finish:", res.finish)
