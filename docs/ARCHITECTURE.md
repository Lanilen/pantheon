# Pantheon Architecture

## Overview

Pantheon is a plug-in, L3-cache-resident online metacognitive supervision layer that runs alongside a **100% frozen** reasoning LLM. On `Qwen3.5-0.8B`, the complete GGUF v3 sidecar is `10.69 MiB` with `~170K–350K` active parameters per step (`34.26 MiB` on `Qwen3.5-9B`).

## How It Works (Intuition)

Instead of modifying the base model, Pantheon attaches three tiny neural monitors that watch the model's internal hidden state as it thinks inside `<think>...</think>`:

1. **`Olympus` (the generalist)** stays active on every token and learns the universal internal signature of a model about to doubt itself or hit a dead end.
2. **`Dodekatheon` (12 domain specialists)** adds a small, prompt-routed correction for the specific task at hand — math (`apollo`), coding (`artemis`), debugging (`hephaestus`), logic (`athena`), and eight other domains. A lightweight prompt router chooses the active specialist once after prefill, so per-token cost stays tiny.
3. **`Delphi` (the convergence oracle)** watches independently for the internal signature of a finished thought and injects `</think>\n\n` at a clean line boundary, giving binary thinking models a continuous `low` / `medium` / `high` effort dial.

On hybrid models like `Qwen3.5`, Pantheon also summarizes the model's Gated DeltaNet recurrent states on GPU into just `288 bytes/token` (`384 bytes/token` on `9B`) so the CPU-resident monitors can see both attention-layer hidden states and recurrent memory dynamics with almost zero overhead.

The detailed signal flow, feature layouts, module specs, and GGUF v3 binary format follow below.

---

## High-Level Signal Flow

![Pantheon v2 + Delphi Architecture](assets/pantheon_architecture.png)

```text
Prompt prelude hidden state h_anchor (layer ~1/3 depth, once per sequence)
      │
      ▼
12-Way Cosine/MLP Prompt Router  ──►  top_k specialist weights w_e
                                      + per-domain guardrails
                                        (max_rewinds, min_think, max_depth)

Per decode step inside <think>:
  [h_t, h_t - h_{t-1}, h_t - h_t0, state_feats (4 * N_lin), 6 scalars]
      │
      ├──► Stage 1: strict_pre MoE  =  Olympus(x) + α_pre · Σ w_e · Expert_e(x)
      │       ├─ binary logit  (backtrack imminent?)
      │       └─ 3-class depth head (rewind 1 / 2 / 3 units back)
      │
      ├──► Stage 2: onset MoE       =  Olympus(x) + α_on  · Σ w_e · Expert_e(x)
      │       └─ binary logit  (lexical backtrack onset confirmed?)
      │
      └──► Delphi Convergence Oracle (171K params, standalone GRU expert)
              └─ P(ready_to_close_think)  ──►  3-token streak -> clean </think>\n\n
```

---

## Core Modules

### 1. Per-Step Feature Vector (`pantheon/model.py`, `pantheon/types.py`)

Every Pantheon expert consumes the same architecture-agnostic per-step observation:

| Feature Group | Dimension | Description |
| :--- | :---: | :--- |
| Hidden state `h_t` | `d_model` | Monitored layer activation (~2/3 depth; layer `15` on `0.8B`, layer `19` on `9B`). |
| Local velocity `h_t - h_{t-1}` | `d_model` | Step-to-step representation shift. |
| Unit drift `h_t - h_{t0}` | `d_model` | Drift relative to the active thought-unit checkpoint `t0`. |
| Recurrent state features `state_feats` | `4 × N_linear` (`0` on pure-KV) | Per linear-attention/GDN layer summary: `[log_norm, delta_norm, cos_prev, drift_t0]` (`72` floats for 18 GDN layers on `0.8B`, `96` floats for 24 GDN layers on `9B`). |
| Pacing & uncertainty scalars | `6` | `[log1p(tokens_since_t0), entropy, top1_prob, top1-top2 margin, halt_prob, step_norm]`. |

On `llama.cpp` Vulkan, the GDN state summary is computed via a 2-stage on-GPU reduction (`recr_feat_gpu`), reducing GPU→CPU telemetry transfer from `~18 MB/token` down to **`288 bytes/token`** (`72 × 4` bytes on `0.8B`) and using a single-pass `m1 - 20.0` logit cutoff that skips `>99%` of the 248K vocabulary with `<1e-7` entropy error.

### 2. Expert Architecture (`Olympus`, Specialists, and `Delphi`)

Every `Expert` (`pantheon/model.py`) is a compact bottlenecked GRU probe:

1. **Dual-branch input projection:**
   - `h_t`, `h_t - h_{t-1}`, and `h_t - h_{t0}` project through `LayerNorm` + linear bottlenecks (`d_model → bottleneck`, `bottleneck = 64` for `Olympus`/`Delphi`, `32` for domain specialists).
   - `state_feats` and the `6` scalars project through a compact side MLP and concatenate with the hidden projections.
2. **Recurrent temporal core:** Single-layer `GRUCell` (`hidden = 96` for `Olympus`/`Delphi`, `48` for specialists) maintaining step-to-step metacognitive state across `<think>`. Reset cleanly on sequence start and snapshotted/restored on every rewind.
3. **Output heads:**
   - Binary detection logit (`head`: `hidden → 1`).
   - Optional 3-class rewind-depth head (`head_depth`: `hidden → 3`, active on `strict_pre` to choose `depth_back ∈ {0, 1, 2}` units back when trained with `use_depth_head=True`).
4. **Zero-initialized residual specialists:** Every Dodekatheon specialist initializes its output head to zero so adding or routing a specialist starts strictly equivalent to the shared `Olympus` stem and only emits residual corrections:

   ```math
   \text{logit}_t = \text{Olympus}(x_t) + \alpha \sum_{e \in \text{top-}k} w_e \, \text{Expert}_e(x_t)
   ```

Default calibrated mixture weights on `Qwen3.5-0.8B` (`v2`):
- **`strict_pre`:** `top_k = 2`, `residual_scale α = 0.50`
- **`onset`:** `top_k = 1`, `residual_scale α = 0.15`

### 3. Canonical 12-Domain Dodekatheon (`pantheon/domains.py`)

Prompt routing runs **once** after prompt prefill using the prelude hidden vector `h_anchor` (layer `7` on `0.8B`, layer `11` on `9B`).

| Expert | Domain Key | Scope | Default Rewind Policy (`v2`) |
| :--- | :--- | :--- | :--- |
| `apollo` | `math` | Algebra, number theory, quantitative derivations | Full 2-stage rewind (`max_rw = 8`) |
| `artemis` | `code_algo` | Algorithms, Python functions, competitive coding | Delphi-only (`0` unguided rewinds) or `--code-splice-only` (`max_rw = 4`) |
| `hephaestus` | `code_swe` | Software engineering, debugging, systems code | Delphi-only (`0` unguided rewinds) or `--code-splice-only` (`max_rw = 4`) |
| `demeter` | `stem_science` | Physics, chemistry, biology, STEM reasoning | Full 2-stage rewind (`max_rw = 8`) |
| `athena` | `logic_verified` | Formal logic, constraint tracking, deduction | Full 2-stage rewind (`max_rw = 8`) |
| `hestia` | `tabular_data` | Tables, structured records, spreadsheet math | Full 2-stage rewind (`max_rw = 8`) |
| `hermes` | `tool_agent` | Tool calling, JSON schemas, agentic plans | Full 2-stage rewind (`max_rw = 8`) |
| `zeus` | `precise_if` | Strict instruction & format following | Full 2-stage rewind (`max_rw = 8`) |
| `dionysus` | `persona_creative` | Persona conditioning & creative writing | Full 2-stage rewind (`max_rw = 8`) |
| `aphrodite` | `chat_analysis` | Dialogue, rhetorical nuance, commentary | Full 2-stage rewind (`max_rw = 8`) |
| `hera` | `general_qa` | World knowledge & conceptual explanations | Full 2-stage rewind (`max_rw = 8`) |
| `poseidon` | `multilingual` | Cross-lingual reasoning & translation | Full 2-stage rewind (`max_rw = 8`) |

### 4. Per-Head GDN Carryover Gates (`pantheon/gdn_gates.py`)

On hybrid Gated DeltaNet models (like `Qwen3.5`), `GDNHeadGates` stores a tiny learned scalar gate $\alpha_{\ell, h} \in (0, 1)$ per recurrent layer $\ell$ and head $h$ (only `288` parameters on `0.8B`: `18 layers × 16 heads`). When rewinding KV to `t0`, each recurrent state head blends its pre-detour state $S_{t_0}$ with its post-realization state $S_{t_2}$ while preserving per-head Frobenius norm.

### 5. Parameter & Footprint Budget (`Qwen3.5-0.8B` Sidecar)

| Component | Total Params | Active Params / Step | FP16 GGUF Size |
| :--- | :---: | :---: | :---: |
| `strict_pre` (`Olympus` + 12 specialists + router) | `1.29M` | `~349K` (`Olympus` + top-2) | `~4.9 MiB` |
| `onset` (`Olympus` + 12 specialists + router) | `1.29M` | `~260K` (`Olympus` + top-1) | `~4.9 MiB` |
| `Delphi` convergence oracle | `171K` | `171K` | `~0.85 MiB` |
| `GDNHeadGates` (18 × 16) | `288` | `288` | `<2 KiB` |
| **Pantheon v2 Sidecar Total** | **`2.79M`** | **`~780K` (`<0.1%` of 0.8B)** | **`10.69 MiB`** |
| *(Optional companion `+Loop` adapter)* | *`2.62M`* | *`2.62M`* | *`10.00 MiB`* |

---

## Zero-Dependency GGUF v3 Sidecar Format (`pantheon/export_gguf.py`)

`export_pantheon_gguf()` packs an entire trained bundle into a single self-contained **GGUF v3** file readable directly by `llama.cpp` (`llama-pantheon`). Each exported file bundles `strict_pre/`, `onset/`, `delphi.safetensors`, optional `gdn_gates.safetensors`, domain metadata, thresholds, and empirical think quantiles:

- **Metadata keys (`pantheon.*`):** `anchor_layer`, `monitor_layer`, `d_model`, `gdn_dim`, `domains`, `pre.top_k`, `pre.residual_scale`, `pre.threshold`, `onset.top_k`, `onset.residual_scale`, `onset.threshold`, `delphi.threshold_{low,medium,high}`, `domain_max_rewinds`, `domain_min_think`, `domain_max_depth`.
- **Tensor layout:** F16C L3-resident weight matrices (`pre.olympus.*`, `pre.experts.<god>.*`, `pre.router.*`, `onset.*`, `delphi.*`, `gdn_gates.*`).
- **Numerical parity:** Verified `<= 2.53e-07` max absolute logit difference between PyTorch `PantheonKit` and C++ `llama-pantheon` across all probes and heads.

---

## Backend Portability (`pantheon/backends/`)

Pantheon never imports a concrete LLM architecture in its core modules:
- **`HFBackend` (`pantheon/backends/hf.py`):** Drop-in adapter for any HuggingFace `AutoModelForCausalLM`. Automatically detects pure-KV transformers (`gdn_dim = 0`: Llama, Qwen3, Gemma, DeepSeek-R1) vs hybrid KV+GDN models (`gdn_dim = 4 * N_linear`: Qwen3.5).
- **`LooperBackend` (`pantheon/backends/looper.py`):** Lazy-imported adapter supporting recurrent-depth looped models (including `shared_gdn=True` single committed recurrent state).
- **`ModelBackend` (`pantheon/backends/base.py`):** Minimal 4-method protocol (`new_session`, `step`, `snapshot`, `restore`) for plugging in any custom inference engine.
