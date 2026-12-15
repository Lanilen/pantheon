# Training, Adaptation & Native `llama.cpp` Runtime

## Overview

This document covers the end-to-end lifecycle for training a Pantheon v2/v2.1/v2.2 supervision bundle on a new reasoning model, fast `~2–3.5%` recalibration across checkpoints, and deploying the exported GGUF v3 sidecar in `llama.cpp`.

## How the Lifecycle Works

Because Pantheon never updates a single weight of the base LLM, training is fast and self-supervised:
1. **Harvest traces** from a strictly benchmark-disjoint prompt pool while recording compressed hidden-state and GDN telemetry alongside automatic backtrack/convergence labels.
2. **Train the compact sidecar in under a minute** on a single consumer GPU (`Olympus` stem → 12 residual `Dodekatheon` specialists → 12-way prompt router → `Delphi` convergence oracle → auto-calibration).
3. **Export to a single GGUF v3 file** (`10.69 MiB` on `0.8B`, `34.26 MiB` on `9B`) and run natively alongside stock GGUFs in `llama.cpp` with zero Python runtime dependency.

The full pipeline, recalibration commands, and native Vulkan runtime specs follow below.

---

## 1. End-to-End Training Pipeline (`pantheon/training/`)

Training a full 12-domain Pantheon + Delphi sidecar requires **zero backbone weight updates** and takes under **1 minute** on a single consumer GPU once traces are harvested (`51.2 s` wall time on `14600KF + RTX 4070 Ti` for `Qwen3.5-0.8B`).

### Step A: Strict Disjoint Prompt Pool

All Pantheon harvesting prompts must be **strictly disjoint** from both:
1. Any SFT / RLVR training traces used to train the backbone or `+Loop` adapter, and
2. All evaluation benchmarks (enforced via exact normalized hash + 13-word shingle matching + Python entry-point collision checks).

See [`datasets/README.md`](../datasets/README.md) for the exact upstream datasets, splits, and decontamination audits used for `Qwen3.5-0.8B` and `Qwen3.5-9B`.

### Step B: Internal-State Trace Harvesting (`pantheon/training/harvest.py`)

`harvest_traces()` generates `<think>...</think>` rollouts on the target backend (e.g., `HFBackend` or `LooperBackend`) and records compressed per-step features (`h_t`, `h_anchor`, `state_feats`, `6` scalars) alongside automatic self-supervised labels:

- **Adaptive Per-Domain Harvest Caps:** Runs a short pilot (`pilot_n = 6`) per domain to estimate median thinking length and sets `cap = clamp(cap_mult * median_think, min_cap, max_cap)` (`1024..4096` on `9B`), avoiding truncated tails while bounding harvest cost.
- **`label_onset`:** Marks lexical backtrack/contradiction onset tokens inside `<think>`.
- **`label_strict_pre`:** Marks the pre-onset window strictly *before* lexical cue emission (enabling `5–6` token early warning).
- **`label_depth` (Class-Balanced Rewind Depth):** Computes whether the backtrack invalidated `1`, `2`, or `3` thought units back (`depth_back ∈ {0, 1, 2}`), trained with class-balanced cross-entropy (`depth_loss_weight = 0.25`) so the head does not collapse to majority class `0`.
- **`label_delphi` (Convergence Oracle with Unclosed Negatives):** Positive window immediately preceding natural `</think>` on cleanly closed traces; **crucially includes unclosed cap-hitting traces as explicit hard negatives** (`73` train / `25` val unclosed negatives on `0.8B`) so Delphi learns to distinguish genuine convergence from endless loops.
- **Code-Domain Caveat (Bug-Fix Prompt Labeling):** On bug-fix prompts (`"Find and fix the bug..."`), lexical `CONTRADICTION_PATTERNS` matching `\bbug\b` can fire false-positive trace labels when the model discusses the problem's bug rather than its own mistake. In `9B` `v2.1`, bug-fix prompts are therefore used cleanly for **router anchor training** while trace-level `hephaestus` supervision uses clean code-synthesis traces.

### Step C: Unified Bundle Training (`pantheon/training/train.py`)

`train_pantheon_bundle()` executes four stages automatically:

1. **Shared `Olympus` Stem (`epochs = 18`):** Trained across all harvested domains on both `strict_pre` (with `head_depth`) and `onset`.
2. **Residual Dodekatheon Specialists (`epochs = 12`):** Each domain expert trains on its domain's traces as a zero-initialized residual delta on top of frozen `Olympus`.
3. **12-Way Prompt Router:** Trained on prelude hidden vectors `h_anchor` (optionally refit on a larger/augmented balanced anchor set `--router-anchors` without re-harvesting full traces!).
4. **`Delphi` Oracle (`epochs = 18`):** Trained independently on convergence windows + unclosed negatives, then calibrated against empirical domain think-length quantiles (`low`, `medium`, `high`).
5. **Auto-Calibration & Round-Trip Verification:** Grid-searches `(top_k, residual_scale)` on held-out validation traces (optimizing event recall @ `5%` FPR and mean lead time), saves the bundle (`safetensors` + JSON), and verifies exact reload parity.

### Step D (Optional, Add Last): Calibrating & Baking Thanatos (`pantheon/thanatos.py`)

Once baseline benchmarks for the trained Pantheon + Delphi bundle are complete, check whether the model exhibits unclosed tail doomloops. If so, sweep `(kmer_len, window, min_kmer_repeats, sat_ratio)` offline against your baseline traces using the target model's tokenizer (`python -m pantheon.thanatos calibrate --traces ... --tokenizer ...`) to keep closed-trace triggers below `2–3%` while maximizing unclosed capture, then bake the 3 escalating escape phrases into the GGUF sidecar via `python -m pantheon.export_gguf` (customizable with `--thanatos-phrase`). See [`docs/THANATOS.md`](THANATOS.md) for the complete calibration playbook and `llama-pantheon-eval` flags.

#### Reference Validation Metrics (`Qwen3.5-0.8B` Pantheon v2 Bundle)
- **Router Top-1 Domain Accuracy (12-way):** `80.8%` (`215` train / `73` val traces)
- **`strict_pre` MoE (`top_k=2, α=0.50`):** `98/104` event recall @ `5%` FPR, **`5.9` tokens mean lead time**, depth accuracy `75.7%`
- **`onset` MoE (`top_k=1, α=0.15`):** AUROC **`0.9907`**, **`310/310` (`100%`)** event recall @ `5%` FPR, `3.82` tokens lead time
- **`Delphi` Convergence Oracle:** AUROC **`0.9953`** (`48` closed + `25` unclosed val traces)
- **Total Training Time:** **`51.2 s`** (`14600KF + RTX 4070 Ti`)

---

## 2. Fast ~2–3.5% Checkpoint Recalibration (`pantheon/training/adapt.py`)

When adapting an existing Pantheon bundle after fine-tuning, RLVR, or quantizing the backbone:

```python
from pantheon import PantheonMoE
from pantheon.training import recalibrate_bundle

pan = PantheonMoE.load_bundle("./bundle/strict_pre", device="cuda")
stats = recalibrate_bundle(
    pan,
    small_domain_traces,
    target="label_strict_pre",
    epochs=6,
    device="cuda",
)
pan.save_bundle("./adapted_bundle/strict_pre")
```

`recalibrate_bundle()` freezes the input projections and GRU trunks (`~96.5–97.8%` of weights) and updates only LayerNorms, linear output heads, and the prompt router on a tiny refresh harvest in seconds.

---

## 3. Native `llama.cpp` Vulkan BF16 Deployment

### Exporting the GGUF v3 Sidecar

```bash
python -m pantheon.export_gguf \
  --bundle ./pantheon_bundle \
  --out ./qwen35-0.8b-pantheon-v2.gguf \
  --anchor-layer 7 \
  --monitor-layer 15 \
  --base-name Qwen3.5-0.8B
```

### Production Inference Invocation (`Col 4 v2`)

```bash
llama-pantheon-eval \
  -m Qwen3.5-0.8B-BF16.gguf \
  -ngl 99 -c 20480 -b 512 -ub 512 -fa on -ctk f16 -ctv f16 \
  --loop-adapter qwen35-0.8b-loop-shared-gdn.gguf \
  --loop-passes 4 --loop-halt-thr 0.92 \
  --loop-skip-thr-think 0.95 --loop-skip-thr-answer 0.95 --loop-omega 0.0 \
  --pantheon qwen35-0.8b-pantheon-v2.gguf \
  --pantheon-effort medium \
  --rw-temp-mode step --rw-temp-val 0.4 --rw-temp-step-offset 1 \
  --rw-temp-cooloff-mult 1.5 --rw-temp-cool-after-think \
  --code-splice-only --code-strict-guard --code-max-rewinds 4 --code-rewind-alpha 1.0 \
  --prompts prompts.jsonl --out results.jsonl
```

### Key Native Runtime Optimizations & Measured Throughput (`0.8B`, Vulkan BF16)

- **Async Vulkan queue synchronization** around split-phase handoffs and GDN state captures (required for deterministic execution across AMD RADV and NVIDIA Vulkan).
- **On-GPU batched GDN snapshot pool** + **9-op zero-intermediate `recr_feat_gpu`** reduction (`288 B/tok` GPU→CPU).
- **F16C L3-resident Pantheon weights** + **4-thread OpenMP** + **skip outside `<think>`** + **direct greedy argmax**.
- **PyTorch ↔ GGML parity:** `<= 2.53e-07` max absolute error verified via `test-pantheon`.

| Hardware (`Qwen3.5-0.8B` BF16, `-c 20480`, Full `Col 4 v2`) | Measured Effective `fwd/s` | VRAM (`-c 20480`) |
| :--- | :---: | :---: |
| `14600KF + RTX 4070 Ti` (NVIDIA Vulkan) | **`142 – 149 fwd/s`** | `~2.4 GiB` |
| `1920X + R9700` (AMD RDNA4 RADV) | **`133 – 143 fwd/s`** | `~2.4 GiB` |
| `1920X + RX Vega` (AMD Vega HBM2 RADV) | **`78 – 85 fwd/s`** | `~2.4 GiB` |
| `1920X + RX 480` (AMD Polaris RADV) | **`58 – 61 fwd/s`** | `~2.4 GiB` |
