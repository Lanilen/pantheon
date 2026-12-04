"""Per-head learnable recurrent carry-over gates (`GDNHeadGates`) for hybrid KV+GDN models.

Stores one scalar sigmoid gate `alpha_{l,h} in (0, 1)` per linear-attention head:
  - `alpha -> 0`: hard-rewind head back to thought boundary `t0` (syntax/positional heads)
  - `alpha -> 1`: carry forward from realization `t2` (semantic working-memory heads)

Compatible with checkpoints saved by `bicameral.gdn_gates.GDNHeadGates`.
"""
from __future__ import annotations

import json
import math

import torch
import torch.nn as nn


class GDNHeadGates(nn.Module):
    """Per-head learnable GDN blend gates `alpha_{l,h} = sigmoid(w_{l,h})`."""

    def __init__(self, gdn_layer_indices: list[int], n_heads: int = 16, init_alpha: float = 0.85):
        super().__init__()
        self.gdn_layer_indices = list(gdn_layer_indices)
        self.n_heads = int(n_heads)
        init_logit = math.log(init_alpha / (1.0 - init_alpha))
        self.alpha_logits = nn.Parameter(
            torch.full((len(gdn_layer_indices), self.n_heads), init_logit, dtype=torch.float32)
        )

    def alphas(self) -> torch.Tensor:
        return torch.sigmoid(self.alpha_logits)

    def as_layer_dict(self) -> dict[int, torch.Tensor]:
        a = self.alphas().detach()
        return {il: a[i] for i, il in enumerate(self.gdn_layer_indices)}

    def save(self, path: str) -> None:
        from safetensors.torch import save_file

        save_file({"alpha_logits": self.alpha_logits.detach().cpu()}, path)
        with open(path.rsplit(".", 1)[0] + ".json", "w") as f:
            json.dump({"gdn_layer_indices": self.gdn_layer_indices, "n_heads": self.n_heads}, f, indent=2)

    @classmethod
    def load(cls, path: str, device: str = "cpu") -> "GDNHeadGates":
        from safetensors.torch import load_file

        with open(path.rsplit(".", 1)[0] + ".json") as f:
            meta = json.load(f)
        m = cls(meta["gdn_layer_indices"], meta["n_heads"]).to(device)
        m.load_state_dict(load_file(path, device=str(device)))
        m.eval()
        return m
