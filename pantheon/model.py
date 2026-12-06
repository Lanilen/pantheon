"""Core Pantheon neural modules: `Expert` (Olympus / Specialist / Convergence), `PantheonMoE`,
`PantheonSupervisor`, and clean safetensors bundle I/O.

Architecture overview:
  - `Expert` (~89K–171K params, < 350 KB FP16):
      Reads monitored hidden state `h_t`, thought-boundary drift `h_t - h_{t0}`, optional
      recurrent/GDN state dynamics (`gdn_dim == 0` supported seamlessly for pure-KV models!),
      and 6 uncertainty/pacing scalars through RMSNorm + bottleneck projections + a tiny GRU.
      Emits `(pull_logit, depth_logits, next_gru_state)`.
  - `PantheonMoE` (Olympus + Dodekatheon):
      Always-on shared generalist stem (`Olympus`, ~171K) plus `top_k` prompt-routed tiny
      residual specialists (e.g., 12 domain gods at ~89K each):
          logit = Olympus(x) + residual_scale * sum_{e in top_k(anchor)} w_e * Expert_e(x)
  - `PantheonSupervisor`:
      Stateful online wrapper tracking GRU state and consecutive-trigger streaks for use inside
      `pantheon.engine.generate()`.

Bundle format stores `olympus.safetensors`, `expert_<name>.safetensors`, `router.safetensors`,
`bundle.json`, and optional `delphi.safetensors` (or legacy `convergence.safetensors`).
"""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from pantheon.domains import GOD_TO_DOMAIN
from pantheon.types import SCALAR_DIM, StepTelemetry, pack_scalars


def _rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    xf = x.float()
    return xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * w


@dataclasses.dataclass
class ExpertConfig:
    """Hyperparameters for a single Pantheon `Expert` (Olympus stem, specialist, or Delphi convergence oracle)."""

    d_model: int = 1024
    gdn_dim: int = 0              # 0 for pure-KV models; 4 * N_linear for hybrid KV+GDN models
    scalar_dim: int = SCALAR_DIM
    bottleneck: int = 64
    hidden: int = 96
    use_gru: bool = True
    max_depth_classes: int = 3    # 0 = current thought t_k, 1 = t_{k-1}, 2 = t_{k-2}
    dropout: float = 0.1


class Expert(nn.Module):
    """Tiny (~89K–171K param) temporal supervisor reading hidden + optional cache dynamics."""

    def __init__(self, cfg: ExpertConfig):
        super().__init__()
        self.cfg = cfg
        self.norm_h = nn.Parameter(torch.ones(cfg.d_model))
        self.norm_dh = nn.Parameter(torch.ones(cfg.d_model))
        self.proj_h = nn.Linear(cfg.d_model, cfg.bottleneck)
        self.proj_dh = nn.Linear(cfg.d_model, cfg.bottleneck)
        self.norm_gdn = nn.LayerNorm(cfg.gdn_dim) if cfg.gdn_dim > 0 else None
        self.norm_sc = nn.LayerNorm(cfg.scalar_dim)

        in_dim = 2 * cfg.bottleneck + cfg.gdn_dim + cfg.scalar_dim
        self.fc1 = nn.Linear(in_dim, cfg.hidden)
        self.drop = nn.Dropout(cfg.dropout)
        self.gru = nn.GRU(cfg.hidden, cfg.hidden, batch_first=True) if cfg.use_gru else None
        self.head_pull = nn.Linear(cfg.hidden, 1)
        self.head_depth = nn.Linear(cfg.hidden, cfg.max_depth_classes)
        # Default untrained `head_depth` deterministically to depth_back=0 (nearest thought boundary)
        nn.init.zeros_(self.head_depth.weight)
        nn.init.zeros_(self.head_depth.bias)
        if cfg.max_depth_classes > 0:
            self.head_depth.bias.data[0] = 1.0

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        h_t: torch.Tensor,
        h_t0: torch.Tensor,
        state_feat: torch.Tensor | None,
        scalar_feat: torch.Tensor,
        gru_state: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Forward over `(B, L, ...)` or `(B, ...)` inputs.

        Returns `(pull_logit, depth_logits, next_gru_state)`.
        """
        squeeze_seq = False
        if h_t.ndim == 2:
            h_t = h_t.unsqueeze(1)
            h_t0 = h_t0.unsqueeze(1)
            if state_feat is not None:
                state_feat = state_feat.unsqueeze(1)
            scalar_feat = scalar_feat.unsqueeze(1)
            squeeze_seq = True

        dh = h_t.float() - h_t0.float()
        zh = self.proj_h(_rmsnorm(h_t, self.norm_h))
        zdh = self.proj_dh(_rmsnorm(dh, self.norm_dh))
        zs = self.norm_sc(scalar_feat.float())

        parts = [zh, zdh]
        if self.norm_gdn is not None:
            if state_feat is None or state_feat.shape[-1] == 0:
                sf_zero = torch.zeros((*h_t.shape[:-1], self.cfg.gdn_dim), device=h_t.device, dtype=torch.float32)
                parts.append(self.norm_gdn(sf_zero))
            else:
                parts.append(self.norm_gdn(state_feat.float()))
        parts.append(zs)

        x = torch.cat(parts, dim=-1)
        x = self.drop(F.silu(self.fc1(x)))

        next_state = None
        if self.gru is not None:
            x, next_state = self.gru(x, gru_state)

        pull_logit = self.head_pull(x).squeeze(-1)
        depth_logits = self.head_depth(x)
        if squeeze_seq:
            pull_logit = pull_logit.squeeze(1)
            depth_logits = depth_logits.squeeze(1)
        return pull_logit, depth_logits, next_state

    def save(self, path: str | Path) -> None:
        from safetensors.torch import save_file

        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        save_file({k: v.detach().float().contiguous().cpu() for k, v in self.state_dict().items()}, str(p))
        with open(p.with_suffix(".json"), "w") as f:
            json.dump(dataclasses.asdict(self.cfg), f, indent=2)

    @classmethod
    def load(cls, path: str | Path, device: str = "cpu") -> "Expert":
        from safetensors.torch import load_file

        p = Path(path)
        with open(p.with_suffix(".json")) as f:
            raw = json.load(f)
        valid = {f.name for f in dataclasses.fields(ExpertConfig)}
        cfg = ExpertConfig(**{k: v for k, v in raw.items() if k in valid})
        model = cls(cfg).to(device)
        model.load_state_dict(load_file(str(p), device=str(device)), strict=True)
        model.eval()
        return model


class PantheonMoE(nn.Module):
    """DeepSeek-MoE-style supervisor: shared Olympus stem + prompt-routed domain specialists.

    Supports both:
      - Shared + residual specialists (`shared_expert != None`):
            out = Olympus(x) + residual_scale * sum_{e in top_k(anchor)} w_e * Expert_e(x)
      - Pure routed specialists (`shared_expert == None`):
            out = sum_{e in top_k(anchor)} w_e * Expert_e(x)
    """

    def __init__(
        self,
        experts: dict[str, Expert],
        top_k: int = 2,
        shared_expert: Expert | None = None,
        residual_scale: float = 0.15,
    ):
        super().__init__()
        if not experts:
            raise ValueError("PantheonMoE requires at least one domain expert")
        self.expert_names = list(experts.keys())
        self.experts = nn.ModuleDict(experts)
        self.shared_expert = shared_expert
        self.residual_scale = float(residual_scale)
        first_cfg = next(iter(experts.values())).cfg
        self.d_model = first_cfg.d_model
        self.top_k = min(int(top_k), len(self.expert_names))
        self.router_norm = nn.Parameter(torch.ones(self.d_model))
        self.router = nn.Linear(self.d_model, len(self.expert_names))

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def active_params(self) -> int:
        """Exact parameter count active per token (Olympus + top_k specialists + router)."""
        shared_p = self.shared_expert.n_params() if self.shared_expert is not None else 0
        spec_p = next(iter(self.experts.values())).n_params()
        router_p = self.router_norm.numel() + sum(p.numel() for p in self.router.parameters())
        return shared_p + self.top_k * spec_p + router_p

    def route(self, prompt_anchor: torch.Tensor | None) -> torch.Tensor:
        """Compute normalized top-k expert weights `(B, E)` from `prompt_anchor` `(B, d_model)`."""
        n = len(self.expert_names)
        if n == 1 or prompt_anchor is None:
            dev = next(self.parameters()).device
            return torch.full((1, n), 1.0 / n, device=dev)
        if prompt_anchor.ndim == 1:
            prompt_anchor = prompt_anchor.unsqueeze(0)
        logits = self.router(_rmsnorm(prompt_anchor, self.router_norm))
        if self.top_k < n:
            topv, topi = logits.topk(self.top_k, dim=-1)
            masked = torch.full_like(logits, float("-inf"))
            masked.scatter_(-1, topi, topv)
            return masked.softmax(dim=-1)
        return logits.softmax(dim=-1)

    def forward(
        self,
        h_t: torch.Tensor,
        h_t0: torch.Tensor,
        state_feat: torch.Tensor | None,
        scalar_feat: torch.Tensor,
        prompt_anchor: torch.Tensor | None = None,
        gru_states: dict[str, torch.Tensor | None] | None = None,
        forced_expert: str | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor | None], torch.Tensor]:
        gru_states = gru_states or {}
        next_states: dict[str, torch.Tensor | None] = {}

        if forced_expert is not None:
            pl, dl, ns = self.experts[forced_expert](
                h_t, h_t0, state_feat, scalar_feat, gru_states.get(forced_expert)
            )
            next_states[forced_expert] = ns
            w = torch.zeros((1, len(self.expert_names)), device=pl.device)
            w[0, self.expert_names.index(forced_expert)] = 1.0
            if self.shared_expert is not None:
                spl, sdl, sns = self.shared_expert(
                    h_t, h_t0, state_feat, scalar_feat, gru_states.get("__shared__")
                )
                next_states["__shared__"] = sns
                pl = spl + self.residual_scale * pl
                dl = sdl + self.residual_scale * dl
            return pl, dl, next_states, w

        weights = self.route(prompt_anchor).to(h_t.device)
        pull_acc = None
        depth_acc = None
        for idx, name in enumerate(self.expert_names):
            wi = weights[:, idx]
            if float(wi.abs().max().item()) == 0.0:
                next_states[name] = gru_states.get(name)
                continue
            pl, dl, ns = self.experts[name](h_t, h_t0, state_feat, scalar_feat, gru_states.get(name))
            next_states[name] = ns
            w_p = wi.view(-1, *([1] * (pl.ndim - 1)))
            w_d = wi.view(-1, *([1] * (dl.ndim - 1)))
            pull_acc = w_p * pl if pull_acc is None else pull_acc + w_p * pl
            depth_acc = w_d * dl if depth_acc is None else depth_acc + w_d * dl
        assert pull_acc is not None and depth_acc is not None
        if self.shared_expert is not None:
            spl, sdl, sns = self.shared_expert(
                h_t, h_t0, state_feat, scalar_feat, gru_states.get("__shared__")
            )
            next_states["__shared__"] = sns
            pull_acc = spl + self.residual_scale * pull_acc
            depth_acc = sdl + self.residual_scale * depth_acc
        return pull_acc, depth_acc, next_states, weights

    def save_bundle(self, bundle_dir: str | Path, *, tag: str = "", extra_meta: dict | None = None) -> Path:
        """Save Olympus stem, all domain experts, router weights, and `bundle.json`."""
        from safetensors.torch import save_file

        sub = Path(bundle_dir)
        sub.mkdir(parents=True, exist_ok=True)
        if self.shared_expert is not None:
            self.shared_expert.save(sub / "olympus.safetensors")
        for name in self.expert_names:
            self.experts[name].save(sub / f"expert_{name}.safetensors")
        router_sd = {
            "router_norm": self.router_norm.detach().float().contiguous().cpu(),
            "router.weight": self.router.weight.detach().float().contiguous().cpu(),
            "router.bias": self.router.bias.detach().float().contiguous().cpu(),
        }
        save_file(router_sd, str(sub / "router.safetensors"))
        meta = {
            "tag": tag or sub.name,
            "gods": list(self.expert_names),
            "domains": [GOD_TO_DOMAIN.get(g, g) for g in self.expert_names],
            "has_olympus": self.shared_expert is not None,
            "top_k": self.top_k,
            "residual_scale": self.residual_scale,
            **(extra_meta or {}),
        }
        with open(sub / "bundle.json", "w") as f:
            json.dump(meta, f, indent=2)
        return sub

    @classmethod
    def load_bundle(cls, bundle_dir: str | Path, device: str = "cpu") -> "PantheonMoE":
        """Load a saved Olympus + Dodekatheon safetensors bundle directory."""
        from safetensors.torch import load_file

        sub = Path(bundle_dir)
        with open(sub / "bundle.json") as f:
            meta = json.load(f)
        olympus_path = sub / "olympus.safetensors"
        olympus = Expert.load(olympus_path, device=device) if olympus_path.exists() else None
        names = meta.get("gods") or meta.get("experts")
        experts = {name: Expert.load(sub / f"expert_{name}.safetensors", device=device) for name in names}
        pan = cls(
            experts,
            top_k=int(meta["top_k"]),
            shared_expert=olympus,
            residual_scale=float(meta["residual_scale"]),
        ).to(device)
        rsd = load_file(str(sub / "router.safetensors"), device=str(device))
        with torch.no_grad():
            pan.router_norm.copy_(rsd["router_norm"])
            pan.router.weight.copy_(rsd["router.weight"])
            pan.router.bias.copy_(rsd["router.bias"])
        pan.eval()
        return pan


class PantheonSupervisor:
    """Online stateful supervisor wrapping a single `Expert` (e.g. Olympus / Delphi)
    or a routed `PantheonMoE` (Olympus + Dodekatheon).
    """

    def __init__(
        self,
        model: Expert | PantheonMoE,
        *,
        threshold: float = 0.72,
        min_consecutive: int = 2,
        device: str = "cuda",
        forced_expert: str | None = None,
        label: str = "pantheon",
        use_depth_head: bool = False,
    ):
        self.model = model.to(device).eval()
        self.threshold = float(threshold)
        self.min_consecutive = int(min_consecutive)
        self.device = device
        self.forced_expert = forced_expert
        self.label = label
        self.use_depth_head = bool(use_depth_head)
        self._prompt_anchor: torch.Tensor | None = None
        self._gru_state = None
        self._streak = 0
        self.last_route_weights: dict[str, float] = {}

    def reset(self, prompt_anchor: torch.Tensor | None = None) -> None:
        self._prompt_anchor = prompt_anchor.detach().to(self.device) if prompt_anchor is not None else None
        self._gru_state = None
        self._streak = 0
        self.last_route_weights = {}
        if isinstance(self.model, PantheonMoE) and self._prompt_anchor is not None:
            with torch.no_grad():
                w = self.model.route(self._prompt_anchor)[0].detach().cpu().tolist()
                self.last_route_weights = {
                    n: round(float(v), 4) for n, v in zip(self.model.expert_names, w) if v > 1e-4
                }

    def on_rewind(self) -> None:
        """Clear transient GRU & streak state after a rewind so post-backtrack state cannot leak."""
        self._gru_state = None
        self._streak = 0

    @torch.no_grad()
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
        h_t = telem.hidden[0].to(self.device).unsqueeze(0)
        h0 = h_t0.to(self.device).unsqueeze(0) if h_t0 is not None else h_t
        sf_cache = state_feat.to(self.device).unsqueeze(0) if state_feat.numel() > 0 else None
        sc = pack_scalars(telem, tokens_since_t0, device=self.device).unsqueeze(0)

        if isinstance(self.model, PantheonMoE):
            pl, dl, self._gru_state, _ = self.model(
                h_t,
                h0,
                sf_cache,
                sc,
                prompt_anchor=self._prompt_anchor,
                gru_states=self._gru_state,
                forced_expert=self.forced_expert,
            )
        else:
            pl, dl, self._gru_state = self.model(h_t, h0, sf_cache, sc, self._gru_state)

        prob = float(torch.sigmoid(pl[0]).item())
        depth_back = int(dl[0].argmax(-1).item()) if self.use_depth_head else 0
        if prob >= self.threshold:
            self._streak += 1
        else:
            self._streak = 0
        if self._streak >= self.min_consecutive:
            self._streak = 0
            return True, prob, depth_back, f"{self.label}:p={prob:.3f}:d={depth_back}"
        return False, prob, depth_back, ""
