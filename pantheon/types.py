"""Core data types for Pantheon online supervision and closed-loop generation."""
from __future__ import annotations

import dataclasses
import math
from typing import Any

import torch


SCALAR_DIM = 6


@dataclasses.dataclass
class StepTelemetry:
    """Internal activations and next-token uncertainty signals from one model step.

    Any `ModelBackend.step()` populates these fields so Pantheon supervisors stay
    completely independent of the underlying LLM architecture.
    """

    anchor: torch.Tensor               # prelude / prompt-routing hidden vector: (B, d_model)
    hidden: torch.Tensor               # main monitored hidden state at last position: (B, d_model)
    entropy: float = 0.0               # next-token predictive entropy (nats)
    top1_prob: float = 0.0             # max softmax probability
    margin: float = 0.0                # top1 - top2 probability margin
    halt_prob: float | None = None     # optional recurrent-depth halt probability
    step_norm: float | None = None     # optional recurrent-depth shift norm
    skip_prob: float | None = None     # optional pass-0 T=1 skip probability
    used_T: int = 1                    # effective depth passes executed (1 for standard LMs)
    m0: torch.Tensor | None = None     # optional pass-0 hidden state (looped backends)


def pack_scalars(
    telem: StepTelemetry,
    tokens_since_t0: int,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Pack the 6 architecture-agnostic uncertainty & pacing scalars into a float32 tensor."""
    return torch.tensor(
        [
            math.log1p(max(0, tokens_since_t0)),
            float(telem.entropy),
            float(telem.top1_prob),
            float(telem.margin),
            float(telem.halt_prob) if telem.halt_prob is not None else 0.0,
            float(telem.step_norm) if telem.step_norm is not None else 0.0,
        ],
        dtype=torch.float32,
        device=device,
    )


@dataclasses.dataclass
class CarryOverSpec:
    """Configuration for what latent state is preserved across a KV cache rewind.

    - For pure-KV transformers: `"hard"` / `"none"` performs an exact KV truncation to `t0`.
    - For hybrid linear-attention / GDN models: `"gdn_blend"` / `"gdn_pivot_delta"` /
      `"gdn_detour_subtract"` rewinds KV to `t0` while transplanting a norm-preserved blend
      of fast-weight recurrent states from the realization window `[t1, t2]`.
    - For looped backends: `"workspace_entry"` / `"gdn_plus_entry"` / `"asymmetric_pass"`
      also steer the recurrent entry mixer post-rewind.
    """

    kind: str = "none"                  # none | hard | gdn_blend | gdn_pivot_delta | gdn_detour_subtract | workspace_entry | asymmetric_pass | gdn_plus_entry
    timing: str = "t2"                  # "t1" (immediate pull) | "t2" (crystallize realization then transplant)
    alpha: float = 0.85                 # recurrent blend weight or pivot-delta gain
    beta: float = 0.0                   # detour-subtraction gain
    layer_range: tuple[int, int] | None = None  # None = all recurrent layers; (lo, hi) = subset
    norm_preserve: bool = True          # preserve per-head Frobenius norm on recurrent surgery
    conv_mode: str = "hard"             # "hard" keeps short causal conv states strictly at t0
    inject_steps: int = 8               # Hook B: post-rewind decode steps receiving nav_vec
    entry_scale: float = 1.0            # Hook B: blend scale
    entry_decay: str = "linear"         # Hook B: "constant" | "linear" | "exp"
    pass_alpha: float = 0.5             # Hook C: pass-1..T-1 blend weight
    nav_source: str = "last"            # "last" | "mean" | "delta"
    per_head_alpha: dict[int, torch.Tensor] | None = None  # optional learned per-head gates {layer_idx: (H,)}


@dataclasses.dataclass
class RewindEvent:
    """Telemetry record for a single committed rewind during generation."""

    rewind_idx: int
    target_unit_id: int
    t0_gen_idx: int
    t1_gen_idx: int
    t2_gen_idx: int
    reason: str
    score: float
    pruned_text: str
    realization_text: str
    carry_stats: dict[str, float]


@dataclasses.dataclass
class GenerationConfig:
    """Configuration for closed-loop Pantheon-supervised generation."""

    thinking: bool = True
    max_new: int = 1024
    temp: float = 0.0
    top_p: float = 0.95
    top_k: int = 20
    presence_penalty: float = 0.0
    seed: int = 0

    # Boundary stack & rewind guardrails
    max_checkpoints: int = 16
    min_unit_tokens: int = 8
    min_rewind_tokens: int = 18
    max_rewinds_per_unit: int = 2
    max_total_rewinds: int = 8
    cooldown_tokens: int = 8
    max_crystal_tokens: int = 56
    min_crystal_tokens: int = 12
    require_confirm: bool = True
    require_substantive: bool = True
    pin_entropy_thr: float | None = 1.5
    snap_device: str | None = "cpu"
    allow_rewind_outside_think: bool = False

    # Optional per-domain rewind guardrails (e.g. conservative code domains so self-checks don't burn budget)
    domain_pre_thresholds: dict[str, float] = dataclasses.field(default_factory=dict)
    domain_max_rewinds: dict[str, int] = dataclasses.field(default_factory=dict)
    domain_max_depth: dict[str, int] = dataclasses.field(default_factory=dict)

    # Thinking-effort knob (via Delphi convergence oracle)
    min_think_tokens: int = 96
    domain_min_think_tokens: dict[str, int] = dataclasses.field(default_factory=dict)

    # Optional backend-specific kwargs (e.g., T, halt_thr, skip_thr for looped backends)
    backend_kwargs: dict[str, Any] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass
class GenerationResult:
    """Output and full metacognitive telemetry of a supervised generation run."""

    prompt_len: int
    final_ids: list[int]
    final_text: str
    finish: str                        # "stop" | "length"
    total_forward_steps: int           # total decode steps computed (including pruned branches)
    final_kv_len: int
    peak_kv_len: int
    rewinds: list[RewindEvent]
    mean_T: float = 1.0
    t1_skip_rate: float = 0.0
    closed_by_supervisor: bool = False
