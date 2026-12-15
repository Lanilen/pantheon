# Pantheon

**A tiny, L3-cache-resident runtime monitor that catches dead-end reasoning branches, rewinds them cleanly out of context, and gives thinking LLMs a continuous effort dial — on top of a 100% frozen model.**

---

## Overview

Pantheon is a plug-in metacognitive supervision layer for reasoning LLMs. It runs alongside an untouched, **100% frozen** backbone — adding zero edits to base weights and requiring no GPU fine-tuning to deploy. On `Qwen3.5-0.8B`, the entire trained sidecar fits in a `10.69 MiB` GGUF v3 file with only `~170K–350K` active parameters per step (`34.26 MiB` on `Qwen3.5-9B`).

Pantheon can run standalone on any thinking model or pair directly with [Looper](https://github.com/Lanilen/looper) (micro-level recurrent depth) inside the [Polaris `llama.cpp` fork (`loop-pantheon-preview`)](https://github.com/Lanilen/llama.cpp/tree/loop-pantheon-preview). On `Qwen3.5-0.8B`, adding Pantheon alone raises reserved 400-problem accuracy by **`+9.25 pp`** (`22.75% → 32.00%`), and the combined Looper + Pantheon stack reaches **`48.50%` (`+25.75 pp`) while shrinking mean KV usage by `−73%`**. The same architecture scales directly to `Qwen3.5-9B`, where the Bicameral stack scores `95.68%` GSM8K, `85.00%` MATH-500, `60.00%` AIME 24/25/26, `86.81%` BBH-27, `85.98%` HumanEval+, and `92.68%` HumanEvalFix in full BF16.

---

## How It Works

Reasoning models think aloud inside `<think>...</think>` — and they have two well-known failure modes:

- **Append-only pollution:** When a model walks down a blind alley, realizes `"Wait, that's wrong..."`, and tries again, the entire failed detour stays behind in the KV cache. Every future token still attends to the mistake, bloating context and often pulling smaller models right back into the same loop.
- **No effort dial:** Binary thinking modes either skip `<think>` entirely or let the model wander until it decides to stop or hits the token cap.

Pantheon fixes both at inference time using three tiny GRU monitors that watch the model's internal hidden state at every step inside `<think>`:

1. **Pick a domain specialist once per prompt (`12-Way Router` → `Olympus` + `Dodekatheon`).** Right after reading the prompt, a lightweight router inspects the prelude hidden state and selects the most relevant domain specialist from a 12-expert roster (math, competitive coding, debugging, formal logic, etc.). That specialist runs as a small residual delta on top of `Olympus`, an always-on generalist monitor.
2. **Spot dead ends early — then wait for the realization.** At each generated token, the monitor predicts whether a backtrack is imminent (`strict_pre`), often firing 5–6 tokens *before* the model writes `"Wait, no..."`. Rather than cutting the model off prematurely, Pantheon opens a short **crystallization window** so the model finishes articulating *what* went wrong (`t1 → t2`) and confirms the mistake (`onset` + lexical/substantive checks).
3. **Erase the failed detour from KV, but remember the lesson.** Once confirmed, Pantheon rewinds the attention KV cache back to a safe structural boundary `t0` — a paragraph break in prose, or a complete function/code block boundary tracked by `CodeBlockTracker` so code is never sliced mid-loop. On hybrid models like `Qwen3.5`, Pantheon does not simply discard what happened during the detour: it transplants a norm-preserved, per-head gated blend (`GDNHeadGates`) of the realization state into the restored Gated DeltaNet recurrent memory. The model drops the polluting tokens while carrying forward the compressed realization of what *not* to repeat.
4. **Close `</think>` cleanly when reasoning converges (`Delphi`).** Independently of rewinds, a tiny convergence oracle (`Delphi`) watches for the internal signature of a completed proof or answer. Once it confirms convergence above a domain-calibrated floor, it injects a clean `</think>\n\n` at a natural line boundary — giving binary thinking models a continuous `low` / `medium` / `high` effort knob.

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
  *(\*`BBH-TSO` is the 100-item `tracking_shuffled_objects` 5 & 7 subset; full 27-subtask `BBH (6,511)` is reported in Table 2 below using official `lm-eval` `bbh_cot_zeroshot` scoring.)*

### 2. Official Zero-Overlap External Leaderboards (All 9 Complete)

*Cap sensitivity audit across `1,200` `32K` traces confirmed **`0` correct answers lost at `16K`** while cutting compute `-45%`. `MMLU-Pro` and full `BBH` ran in `8K` chunks with a full `16K` fairness rerun on every non-doomloop `8K` cap hit (`59` items on `MMLU-Pro`, `3` on `BBH`), matching full `16K` accuracy.*

| Official Benchmark | **Frozen `0.8B` + This Kit** | Stock `0.8B` Reference | Closed | Avg KV | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`MATH-500` (`500`, `16K`)** | **`42.40%`** (`212/500`) | `7.9%` think / `17.0%`¹ / `43.4%` NT | `63.0%` | `6,633` | Beats stock `Qwen3.5-2B` (`30.8%`); `3.3×` shorter than WSP (`21.7K`) |
| **`GSM8K test` (`1,319`, `16K`)** | **`59.29%`** (`782/1,319`) | `13.8%` think / `34.95%`¹ | `92.4%` | `1,643` | **100% zero-shot** (`0` `gsm8k_train` used); beats stock `Qwen3.5-2B` (`58.98%`) |
| **`BBH` (`6,511`, 27 subtasks, `v2.1`)** | **`47.26%`** micro (`47.73%` macro) | — | `80.9%` | `1,938` | Official `lm-eval` `bbh_cot_zeroshot`; `multistep_arith` `92.4%`, `bool_expr` `84.4%`, `penguins` `80.1%` |
| **`MMLU-Pro` (`12,032`)**\* | **`32.41%`** (`3,899/12,032`) | `29.7%`² (non-think) | `68.3%` | `3,620` | 0-shot pass@1 strict closed-think; `biology` `52.0%`, `math` `45.0%`, `chem` `39.9%` (see note `\*`) |
| **`MBPP` / `MBPP+` (`378`, `16K`)** | **`29.37%`** / **`24.87%`** | `17.40%` / `24.07%`¹ | `65.9%` | `6,128` | Beats stock `0.8B` on both & stock `2B` on MBPP (`23.4%`); `97.4%` `artemis` |
| **`HumanEval` / `HumanEval+` (`164`, `16K`)** | **`25.00%`** / **`23.17%`** (`v2`)<br>`17.68%` EvalPlus (`v2.1`) | `14.0%` think / `20.73%`¹ / `22.7%` WSP | `65.2%` (`v2`)<br>`51.2%` (`v2.1`) | `6,091` (`v2`)<br>`8,531` (`v2.1`) | **Mixed-skill ablation:** `v2` (`athena`) & `v2.1` (`100% artemis`) have disjoint wins (`16` vs `7`, union **`27.4%`**) |
| **`HumanEvalPack` (`164`, Fix-Py, `16K`)** | `12.20%` (`v2`) / **`12.20%`** (`v2.1`) | — | `29.9%` (`v2`)<br>`23.8%` (`v2.1`) | `11,268` (`v2`)<br>`12,670` (`v2.1`) | Exact tie (`20/164`) with symmetric disjoint wins (`6` `v2`-only vs `6` `v2.1`-only, union **`15.85%`**) |
| **`LiveCodeBench v6`**‡ (`test6`, `175`, `16K`) | **`7.43%`** (`v2` & `v2.1`) | `1%–2%` | `18.3%` (`v2`)<br>`16.0%` (`v2.1`) | `13,514` (`v2`)<br>`13,956` (`v2.1`) | **`3.5×–7×` stock**; **`30.2%` Easy (`13/43`)**, `0%` Med (`0/52`), `0%` Hard (`0/80`) |
| **`AIME 24/25/26` (`90`, `16K`)** | `0.00%` (`0/90`) | `~0%` | `16.7%` | `13,563` | Clean `0.8B` capacity ceiling (`0` premature closures) |

*(References: `¹` [arXiv:2609.20751 Table 2](https://arxiv.org/abs/2609.20751); `²` official `Qwen3.5-0.8B` model card **non-thinking** score. `\*`Note on `MMLU-Pro`: standard `MMLU-Pro` is officially **5-shot CoT**, whereas our run is strictly **0-shot pass@1** across all `12,032` items with strict `</think>` closure — so it is not directly comparable to 5-shot thinking figures like the HF card's `42.3%`. Full 14-domain breakdown in [`docs/EXPERIMENT_LOGLINE.md`](docs/EXPERIMENT_LOGLINE.md). `‡`Note on `LiveCodeBench v6`: both `0.8B` and `9B` ran strictly on `test6.jsonl` — the newest `175`-problem `v6` shard from `2025-01-04` to `2025-04-06` (`45.7%` Hard) rather than the wider `454`-problem window or `1,055`-problem cumulative `v1–v6` set — to minimize base-model contamination risk.)*

---

## Core Thesis & Prototype Limitations

- **Core Thesis:** Excising polluting reasoning branches from KV while carrying residual corrective context through the recurrent GDN state produces strong accuracy gains in thinking mode with dramatic KV/context compression — as a general, zero-weight-edit plug-in sidecar that scales cleanly across model sizes (`0.8B → 9B+`). On the sister **`qwen-3.5-9B-Bicameral`** release (`Pantheon v2.2` + `768 GDNHeadGates`, all `21,333` official BF16 items), the same frozen architecture reaches `95.68%` `GSM8K`, `85.00%` `MATH-500`, `60.00%` `AIME 24/25/26`, `86.81%` `BBH-27`, `74.88%` 0-shot `MMLU-Pro`, `85.98%` strict `HumanEval+`, `92.68%` `HumanEvalFix`, and `49.14%` `LiveCodeBench v6` (`100%` Easy).
- **Known Prototype Limitations (all data-structuring / training-regime, not fundamental):**
  1. **Pre-selected a priori domains & single-god prompt routing:** Fixing `v2.1` routing to `100%` `artemis`/`hephaestus` on `0.8B` code benchmarks revealed disjoint hits and misses on mixed logic+code tasks (`HumanEval+`: `16` `athena`-only vs `7` `artemis`-only; `HumanEvalPack`: `6` vs `6`), because `0.8B` still needs logic-phase rewinding before emitting code. Even on `9B` — which carries pre-code planning solo through `HumanEval+` (`85.98%`), `HumanEvalPack` (`92.68%`), and `LiveCodeBench v6` Easy (`100.0%`) — that exact same single-god ceiling finally appears on `LiveCodeBench v6` Medium (`51.9%` vs. matched stock `t=0.6` `59.6%`, even as `9B-Bicameral` wins overall `49.14%` vs. `48.00%` at `−40.3%` median tokens). Two clean paths resolve this without altering single-turn benchmarks: multi-round agentic pipelines today (`athena` planning → `artemis`/`hephaestus` coding) so each turn stays domain-specific, and structural intra-trace phase separation in the next generation.
  2. **Post-hoc code-block splicing** (`--code-splice-only`) rather than code-native grammatical rewind units baked into training.
  3. **Post-hoc rewind temperature escalation** (`step2 + 1.5× cooloff`), a blunt attractor-escape lever that is a clear net positive (`+5.8 pp` on `rw >= 2`) but trades off a small number of clean greedy traces.

See [`docs/EXPERIMENT_LOGLINE.md`](docs/EXPERIMENT_LOGLINE.md) for the full chronological log, **including every clean negative experiment and why it was rejected**.

---

## Detailed Documentation & Dataset Manifests

| Document | Contents |
| :--- | :--- |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | `Olympus` + 12-expert `Dodekatheon` MoE, `Delphi`, `GDNHeadGates`, feature layouts, parameter budgets, GGUF v3 binary spec, backend protocol. |
| [`docs/REWIND_AND_CARRYOVER.md`](docs/REWIND_AND_CARRYOVER.md) | 2-stage crystallization `[t0, t1, t2]`, structural `BoundaryStack` + `CodeBlockTracker`, `--code-splice-only`, norm-preserved GDN surgery, `step2 + 1.5×` temperature cooloff. |
| [`docs/TRAINING_AND_ADAPTATION.md`](docs/TRAINING_AND_ADAPTATION.md) | Adaptive-cap harvesting, unified training, `~2–3.5%` checkpoint recalibration, GGUF export, native `llama.cpp` Vulkan BF16 runtime & throughput. |
| [`docs/THANATOS.md`](docs/THANATOS.md) | Thanatos inference-time tail k-mer doomloop catcher — detector math, escalating escape & rollback, tokenizer calibration sweep, GGUF baking & CLI overrides. |
| [`docs/EXPERIMENT_LOGLINE.md`](docs/EXPERIMENT_LOGLINE.md) | Full prototype-to-final empirical logline — **all positives AND all 10 clean negatives (`N1–N10`) with exact methodology & numbers**. |
| [`datasets/README.md`](datasets/README.md) | 3-way isolation & 13-gram decontamination protocol + upstream license table. |
| [`datasets/qwen35-0.8b.md`](datasets/qwen35-0.8b.md) ([`.yaml`](datasets/qwen35-0.8b.yaml)) | Exact upstream datasets, shards, quotas, and routing for `Qwen/Qwen3.5-0.8B`. |
| [`datasets/qwen35-9b.md`](datasets/qwen35-9b.md) ([`.yaml`](datasets/qwen35-9b.yaml)) | Exact upstream datasets, slices, decontamination audit, and `v2.1`/`v2.2` augmentation for `Qwen/Qwen3.5-9B`. |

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
# Export a trained bundle to a single zero-dependency GGUF v3 sidecar (bakes default Thanatos phrases):
python -m pantheon.export_gguf --bundle ./pantheon_bundle --out qwen35-0.8b-pantheon-v2.gguf

# Run with untouched stock Qwen3.5-0.8B GGUF (optional companion --loop-adapter & --thanatos):
llama-pantheon-eval \
  -m Qwen3.5-0.8B-BF16.gguf -ngl 99 -c 20480 -fa on -ctk f16 -ctv f16 \
  --pantheon qwen35-0.8b-pantheon-v2.gguf --pantheon-effort medium \
  --rw-temp-mode step --rw-temp-val 0.4 --rw-temp-step-offset 1 \
  --rw-temp-cooloff-mult 1.5 --rw-temp-cool-after-think \
  --code-splice-only --code-strict-guard --code-max-rewinds 4 --code-rewind-alpha 1.0 \
  --thanatos \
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
│   ├── thanatos.py           # Thanatos tail k-mer doomloop detector & offline calibration CLI
│   ├── export_gguf.py        # Zero-dependency GGUF v3 sidecar exporter (<= 2.53e-07 parity, bakes Thanatos phrases)
│   ├── backends/             # ModelBackend protocol, HFBackend, lazy LooperBackend
│   └── training/             # harvest.py, train.py, adapt.py, metrics.py
├── docs/                     # Architecture, Rewind/Carryover, Training, Thanatos, Experiment Logline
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
