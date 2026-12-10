# Pantheon

**Pantheon** is a lightweight (~`170K–350K` active parameters per step, `10.69 MiB` GGUF v3 sidecar on `0.8B`, L3-cache resident) online metacognitive supervision layer for reasoning LLMs — operating on top of a **100% frozen backbone** with zero base-weight modifications.

During `<think>...</think>` generation, Pantheon reads internal activations, thought-boundary drift, next-token uncertainty, and (on hybrid linear-attention/GDN models like `Qwen3.5`) compressed recurrent state dynamics (`288 B/token` on GPU) to provide two capabilities:

1. **Pre-Backtrack Detection, Structural Cache Rewind & Recurrent Carryover (`Olympus` + 12-Expert `Dodekatheon` MoE)**
   - Detects dead-end branches **before** or **at** lexical onset (`"Wait, no..."`, `"Actually, that's wrong..."`), lets the model crystallize its realization (`t1 → t2`), truncates the polluting detour out of the attention KV cache back to a safe structural boundary `t0` (`BoundaryStack` + `CodeBlockTracker`), and carries the corrective residual context forward via norm-preserved GDN recurrent state surgery (`GDNHeadGates`).
2. **Continuous Thinking-Effort Control (`Delphi` Convergence Oracle)**
   - Detects when internal reasoning has converged strictly inside `<think>` and cleanly injects `</think>\n\n` at a natural line/paragraph boundary — giving binary thinking models a continuous `low` / `medium` / `high` effort knob.

---

## Headline Results (`Qwen/Qwen3.5-0.8B`, 100% Frozen Backbone, Native Vulkan BF16)

Evaluated natively in `llama.cpp` Vulkan BF16 (`f16` KV cache, zero expert skipping, strict closed-think grading) across `14600KF + RTX 4070 Ti`, `1920X + R9700`, `1920X + RX Vega`, and `1920X + RX 480`:

### 1. Reserved `2×2` Factorial & `Col 4 v2` Validation (`n=400`, `32K` Cap)

![2x2 Factorial Accuracy and KV Efficiency](docs/assets/factorial_2x2_and_kv.png)

| Config (`0.8B` Frozen Backbone) | `MATH-500` | `GSM8K` | `BBH-TSO`\* | `MBPP+` | **Macro (`400`)** | Closed | Mean KV |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| *Ref: Base `2K` Non-Think* | `26%` | `42%` | `34%` | `26%` | `32.00%` | — | `1,020` |
| **Col 1: Stock Base (`32K` think)** | `7%` | `14%` | `42%` | `28%` | `22.75%` | `33.8%` | `25,240` |
| **Col 3: Base + Pantheon v2 + Delphi** (`10.69 MiB`) | `19%` | `30%` | `58%` | `21%` | `32.00%` (`+9.25 pp`) | `45.0%` | `22,465` (`-11%`) |
| **Col 2: `+Loop` Only** (`10.00 MiB`) | `43%` | `62%` | `60%` | `25%` | `47.50%` (`+24.75 pp`) | `77.5%` | `7,897` (`-69%`) |
| **Col 4: `+Loop + Pantheon v2`** (`t=0.0`) | `43%` | `62%` | `59%` | `26%` | `47.50%` | `81.8%` | `6,501` (`-74%`) |
| **Col 4 v2: `+Loop + Pantheon v2` Prod** (`step2` + `code-splice-only`) | **`44%`** | **`64%`** | **`61%`** | `25%` | **`48.50%`** (`+25.75 pp`) | `80.5%` | **`6,860`** (`-73%`) |

- **Rewind Thermal Law replicated out-of-sample (`n=400`):** `rw=0..1` stays strictly greedy (`0` net loss on `rw=1`), while stuck multi-rewind chains (`rw >= 2`, `n=86`) jump **`+5.8 pp`** (`41.9% → 47.7%`, `+10 wins / -5 losses`).
- **Massive context & KV compression:** `BBH-TSO` (`tracking_shuffled_objects` 5 & 7, `[64:164]`) hits **`61%` at `545` average KV tokens (`100%` closed)**; `GSM8K` hits **`64%` at `2,326` KV (`-21.4%` vs `t=0.0`)**.
  *(\*`BBH-TSO` is the 100-item `tracking_shuffled_objects` 5 & 7 subset; full 27-subtask `BBH (6,511)` runs separately on `v2.1` with official `lm-eval` `bbh_cot_zeroshot` scoring.)*

### 2. Official Zero-Overlap External Leaderboards (`Col 4 v2`, `16K` Cap — Core 6 Complete)

*(Cap sensitivity audit across `1,200` `32K` traces confirmed **`0` correct answers lost at `16K`** while cutting compute `-45%`. Full `MBPP+ (378)`, `MMLU-Pro (12,032)`, and `v2.1` code-router refresh in progress.)*

| Official Benchmark (`16K` Cap) | **Frozen `0.8B` + Col 4 v2** | Stock `0.8B` Reference | Closed | Avg KV | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`MATH-500` (`500`)** | **`42.40%`** (`212/500`) | `7.9%` think / `43.4%` non-think | `63.0%` | `6,633` | `3.3×` shorter than WSP (`21.7K`); `[0:100]` `47%` |
| **`GSM8K test` (`1,319`)** | **`59.29%`** (`782/1,319`) | `13.8%` think / `42%` non-think | `92.4%` | `1,643` | **100% zero-shot** (`0` `gsm8k_train` used!) |
| **`LiveCodeBench v6` (`175`)** | **`7.43%`** (`13/175`) | `1%–2%` | `18.3%` | `13,514` | **`3.5×–7×` stock**; **`30.2%` on Easy** (`13/43`) |
| **`HumanEval+` (`164`, EvalPlus)** | **`23.17%`** (`38/164`) | `14.0%` think / `16.0%` non-think / `22.7%` WSP | `65.2%` | `6,091` | Beats stock & WSP *despite `99.4%` OOD misrouting to `athena`*; `rw <= 1` hits `40.0%` |
| **`HumanEvalPack` (`164`, Fix-Py)** | `12.20%` (`20/164`) | — | `29.9%` | `11,268` | Natural A/B: `artemis` **`21.9%`** (`2.23×`) vs misrouted `athena` `9.8%` |
| **`AIME 24/25/26` (`90`)** | `0.00%` (`0/90`) | `~0%` | `16.7%` | `13,563` | Clean `0.8B` capacity ceiling (`0` premature closures) |

---

## Core Thesis & Prototype Limitations

- **Core Thesis:** Excising polluting reasoning branches from KV while carrying residual corrective context through the recurrent GDN state produces strong accuracy gains in thinking mode with dramatic KV/context compression — as a general, zero-weight-edit plug-in sidecar that scales cleanly across model sizes (`0.8B → 9B+`).
- **Known Prototype Limitations (all data-structuring / training-regime, not fundamental):**
  1. **Pre-selected a priori domains** rather than clustering traces empirically by branching type and length (causing OOD prompt-format misrouting on docstring code prompts).
  2. **Post-hoc code-block splicing** (`--code-splice-only`) rather than code-native grammatical rewind units baked into training.
  3. **Post-hoc rewind temperature escalation** (`step2 + 1.5× cooloff`), a blunt attractor-escape lever that is a clear net positive (`+5.8 pp` on `rw >= 2`) but trades off a small number of clean greedy traces.

See [`docs/EXPERIMENT_LOGLINE.md`](docs/EXPERIMENT_LOGLINE.md) for the full chronological log, **including every clean negative experiment and why it was rejected**.

---

## Architecture Overview

![Pantheon v2 + Delphi Architecture](docs/assets/pantheon_architecture.png)

```text
Prompt prelude anchor ──► 12-Way Prompt Router (once per sequence)
                                │
             ┌──────────────────┴──────────────────┐
             ▼                                     ▼
     Olympus (shared stem)              Top-k Dodekatheon Specialists
     171K params (~342 KB FP16)         89K params each (~178 KB FP16)
     always active                      zero-init residual deltas
             │                                     │
             └───────────► logit = Olympus(x) + α · Σ w_e · Expert_e(x)
                                                   │
                 ┌─────────────────────────────────┴──────────────────────────────┐
                 ▼                                                                ▼
     2-Stage Backtrack Supervisor                                      Delphi Oracle (171K)
     (strict_pre + onset + depth head)                                 (thinking-effort knob)
                 │                                                                │
                 ▼                                                                ▼
     Structural BoundaryStack + CodeBlockTracker                       Clean </think> closure
     KV truncate + norm-preserved GDN carryover                        at low / medium / high
```

---

## Documentation & Dataset Manifests

| Document | Contents |
| :--- | :--- |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | `Olympus` + 12-expert `Dodekatheon` MoE, `Delphi`, `GDNHeadGates`, feature layouts, parameter budgets, GGUF v3 binary spec, backend protocol. |
| [`docs/REWIND_AND_CARRYOVER.md`](docs/REWIND_AND_CARRYOVER.md) | 2-stage crystallization `[t0, t1, t2]`, structural `BoundaryStack` + `CodeBlockTracker`, `--code-splice-only`, norm-preserved GDN surgery, `step2 + 1.5×` temperature cooloff. |
| [`docs/TRAINING_AND_ADAPTATION.md`](docs/TRAINING_AND_ADAPTATION.md) | Adaptive-cap harvesting, unified training, `~2–3.5%` checkpoint recalibration, GGUF export, native `llama.cpp` Vulkan BF16 runtime & throughput. |
| [`docs/EXPERIMENT_LOGLINE.md`](docs/EXPERIMENT_LOGLINE.md) | Full prototype-to-final empirical logline — **all positives AND all 10 clean negatives (`N1–N10`) with exact methodology & numbers**. |
| [`datasets/README.md`](datasets/README.md) | 3-way isolation & 13-gram decontamination protocol + upstream license table. |
| [`datasets/qwen35-0.8b.md`](datasets/qwen35-0.8b.md) ([`.yaml`](datasets/qwen35-0.8b.yaml)) | Exact upstream datasets, shards, quotas, and routing for `Qwen/Qwen3.5-0.8B`. |
| [`datasets/qwen35-9b.md`](datasets/qwen35-9b.md) ([`.yaml`](datasets/qwen35-9b.yaml)) | Exact upstream datasets, slices, decontamination audit, and `v2.1` augmentation for `Qwen/Qwen3.5-9B`. |

---

## Installation & Quickstart

```bash
pip install -e .          # core (torch + safetensors)
pip install -e ".[hf]"    # adds transformers for HFBackend
```

### Python (`PantheonKit`)

```python
from pantheon import HFBackend, PantheonKit

# Works automatically on pure-KV transformers (Llama, Qwen3, Gemma, DeepSeek-R1)
# AND hybrid KV+GDN models (Qwen3.5).
backend = HFBackend.from_pretrained("Qwen/Qwen3.5-0.8B", device="cuda")
kit = PantheonKit.load("/path/to/pantheon_bundle", device="cuda")

res = kit.generate(backend, "Solve: 17 * 24 - 19", effort="medium", max_new=1024)
print(res.final_text)
print(f"rewinds={len(res.rewinds)}, kv={res.final_kv_len}, closed_by_sup={res.closed_by_supervisor}")
```

### Native `llama.cpp` Sidecar CLI (Exported GGUF v3)

```bash
# Export a trained bundle to a single zero-dependency GGUF v3 sidecar:
python -m pantheon.export_gguf --bundle ./pantheon_bundle --out qwen35-0.8b-pantheon-v2.gguf

# Run with untouched stock Qwen3.5-0.8B GGUF (optional companion --loop-adapter):
llama-pantheon-eval \
  -m Qwen3.5-0.8B-BF16.gguf -ngl 99 -c 20480 -fa on -ctk f16 -ctv f16 \
  --pantheon qwen35-0.8b-pantheon-v2.gguf --pantheon-effort medium \
  --rw-temp-mode step --rw-temp-val 0.4 --rw-temp-step-offset 1 \
  --rw-temp-cooloff-mult 1.5 --rw-temp-cool-after-think \
  --code-splice-only --code-strict-guard --code-max-rewinds 4 --code-rewind-alpha 1.0 \
  --prompts prompts.jsonl --out results.jsonl
```

See [`examples/quickstart_hf.py`](examples/quickstart_hf.py), [`examples/quickstart_looper.py`](examples/quickstart_looper.py), and [`examples/custom_backend.py`](examples/custom_backend.py) for complete runnable scripts.

---

## Repository Layout

```text
pantheon/
├── pantheon/
│   ├── types.py              # StepTelemetry, CarryOverSpec, GenerationConfig, GenerationResult
│   ├── domains.py            # Canonical 12-domain Dodekatheon registry & default guardrails
│   ├── model.py              # Expert (Olympus / Specialist / Delphi), PantheonMoE, PantheonSupervisor
│   ├── boundaries.py         # BoundaryStack, CodeBlockTracker, lexical & substantive filters
│   ├── cache.py              # Pure-KV and hybrid KV+GDN snapshot, rewind & norm-preserved surgery
│   ├── gdn_gates.py          # Per-head GDN carryover gates (GDNHeadGates)
│   ├── engine.py             # Model-agnostic closed-loop generate() engine & PantheonKit
│   ├── export_gguf.py        # Zero-dependency GGUF v3 sidecar exporter (<= 2.53e-07 parity)
│   ├── backends/             # ModelBackend protocol, HFBackend, lazy LooperBackend
│   └── training/             # harvest.py, train.py, adapt.py, metrics.py
├── docs/                     # Architecture, Rewind/Carryover, Training, Experiment Logline
├── datasets/                 # Model-specific dataset manifests & routing specs (0.8B & 9B)
├── examples/                 # HF, Looper, and custom backend quickstarts
└── tests/                    # Full unittest suite (cache, model, engine, boundaries, GGUF, training)
```

---

## Running Tests

```bash
python -m unittest discover -s tests -v
```

---

## License

Code in this repository is licensed under the [MIT License](LICENSE). Pretrained sidecar bundles released alongside specific base models follow the corresponding base model license (e.g. Apache-2.0 for Qwen3.5 derivatives).
