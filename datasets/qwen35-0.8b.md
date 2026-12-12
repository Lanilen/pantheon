# Dataset Manifest: `Qwen/Qwen3.5-0.8B`

Complete provenance, upstream sources, exact slices, quotas, and routing destinations for **`Qwen/Qwen3.5-0.8B`** (`+Loop` SFT, `+Loop` Dr.GRPO RLVR, `Pantheon v2 + Delphi`, dev/calibration slices, reserved `n=400` validation suite, and 8 official `16K` leaderboards).

Machine-readable spec: [`qwen35-0.8b.yaml`](qwen35-0.8b.yaml).

---

## 1. Shared 12-Domain Dodekatheon Corpus (`seed = 42`, `max_len = 2,048`)

Built with deterministic `70% / 30%` prompt-hash splitting into two **zero-overlap** pools (`loop_vs_pantheon_exact_overlap: 0`, `surviving_eval_overlaps: 0`):
- **`loop_train_traces.jsonl` (`11,604` traces):** `9,124` `<think>` + `2,480` direct no-think retention traces.
- **`pantheon_pool.jsonl` (`5,200` prompts):** Strictly disjoint prompts reserved exclusively for Pantheon / Delphi trace harvesting and unseen code dev ablations.

### Upstream Sources & Shard/Slice Selectors

| Upstream HF Repo | License | Exact Files / Shards / HTTP Ranges | Domain Routing Target(s) |
| :--- | :--- | :--- | :--- |
| `allenai/Dolci-Think-SFT-Clean-v2` | ODC-By | Sampled parquet shards (`data/train-XXXXX-of-00128.parquet`) | `code_algo` (`Dolci Think Python Algorithms`), `code_swe` (`Nemotron Code`), `precise_if` (`Dolci Think Precise IF`), `persona_creative` (`Persona Precise IF`), `chat_analysis` (`Wildchat`), `logic_verified` (`SYNTHETIC-2-SFT-Verified`), `multilingual` (`Aya`), `stem_science` (`OpenThoughts3 STEM`), `general_qa` (`OpenAssistant`), `safety_abstain` (`WildGuardMix`, `WildJailbreak`) |
| `nvidia/Llama-Nemotron-Post-Training-Dataset` | CC-BY-4.0 | Spaced HTTP-range slices: `SFT/math/math_v1.1.jsonl` (24 × 16 MB), `SFT/science/science.jsonl` (16 × 12 MB), `SFT/code/code_v1.1.jsonl` (20 × 16 MB), `SFT/chat/chat.jsonl` (8 × 12 MB), `SFT/safety/safety.jsonl` (4 × 8 MB) | `math` (`apollo`), `stem_science` (`demeter`), `code_swe` (`hephaestus`), `chat_analysis` (`aphrodite`), `safety_abstain` |
| `HuggingFaceTB/smoltalk2` | Apache-2.0 | `SFT/smolagents_toolcalling_traces_think`, `hermes_function_calling_v1_no_think`, `table_gpt_Qwen3_32B_think`, `table_gpt_no_think`, `Mixture_of_Thoughts_science_no_think`, `aya_dataset_Qwen3_32B_think`, `smoltalk_everyday_convs_reasoning_Qwen3_32B_think`, `smoltalk_systemchats_Qwen3_32B_think` | `tool_agent` (`hermes`), `tabular_data` (`hestia`), `stem_science` (`demeter`), `multilingual` (`poseidon`), `general_qa` (`hera`) |
| `allenai/tulu-3-sft-mixture` | ODC-By | `data/train-XXXXX-of-00006.parquet` (direct no-think mode only) | `math`, `code_algo`, `code_swe`, `precise_if`, `chat_analysis`, `general_qa`, `multilingual`, `safety_abstain` |

### Exact Audited Per-Domain Quotas

| Domain | Pantheon Expert | `loop_think` | `loop_direct` | `pantheon_pool` |
| :--- | :--- | :---: | :---: | :---: |
| `math` | `apollo` | `957` | `240` | `500` |
| `code_algo` | `artemis` | `960` | `240` | `500` |
| `code_swe` | `hephaestus` | `556` | `160` | `350` |
| `stem_science` | `demeter` | `960` | `240` | `500` |
| `logic_verified` | `athena` | `491` | `200` | `450` |
| `tabular_data` | `hestia` | `640` | `160` | `350` |
| `tool_agent` | `hermes` | `640` | `160` | `350` |
| `precise_if` | `zeus` | `800` | `200` | `450` |
| `persona_creative` | `dionysus` | `800` | `200` | `450` |
| `chat_analysis` | `aphrodite` | `800` | `200` | `450` |
| `general_qa` | `hera` | `640` | `160` | `350` |
| `multilingual` | `poseidon` | `640` | `160` | `350` |
| `safety_abstain` | *(calibration)* | `240` | `160` | `150` |
| **Total** | **12 experts + cal** | **`9,124`** | **`2,480`** | **`5,200`** |

---

## 2. Companion `+Loop` Training Splits (Zero `GSM8K` Train!)

1. **Stage-1 & Stage-2 Loop SFT + `SkipGateHead`:**
   - Synthetic algorithmic recurrence tasks (`v3+rg_chain`, steps `5..10`) + general retention traces from `loop_train_traces.jsonl`.
   - **Zero `gsm8k_train`**, zero `MBPP+`, zero `HumanEval+`, zero `MATH-500`.
2. **Dr.GRPO RLVR (`rlvr_grpo.py`):**
   - Source: `EleutherAI/hendrycks_math` (`train-*.parquet`, **Levels 1–4 only**), 13-word shingle + exact-hash decontaminated against `MATH-500`, `GSM8K test`, and `AIME 24/25/26`.
   - **Zero `gsm8k_train` used** — all `GSM8K test` performance (`59.29%` full `1,319`, `64%` `[0:100]`) is **100% zero-shot transfer**!

---

## 3. Pantheon v2 & v2.1 + Delphi Harvest & Training (`0.8B`)

- **v2 (`bundle_shared_gdn_v2_baldepth`):** Exclusively `pantheon_pool.jsonl` (`5,200` prompts) — `288` full internal-state traces split **`215` train / `73` val** (`142` closed + `73` unclosed hard negatives in train; `48` closed + `25` unclosed hard negatives in val). 12-way router val top-1 **`80.82%`**, `Delphi` val AUROC **`0.9953`**, `GDNHeadGates` (`18 × 16 = 288` params).
- **v2.1 (`bundle_shared_gdn_v2_1`, `qwen35-0.8b-pantheon-v2_1.gguf`):**
  - **Expanded 12-way router (`3,567` prompts, `0` `gsm8k_train`, `0` eval overlap):** Combines `330` `artemis` anchors (`110` Dolci prose + `130` AceCode docstring/bare/TDD + `90` pre-2024 `TACO-verified` competitive stdin/starter), `237` `hephaestus` anchors (`150` Nemotron Code + `87` AceCode bug-fix, router anchors only), and `300`/domain across the remaining 10 domains from `pantheon_pool.jsonl`, with ~`16.7%` generic system headers to prevent system-token shortcuts.
  - **Harvest addition:** `24` stratified `artemis_aug` docstring/TDD traces (`8` fenced + `8` bare + `8` assert-TDD) appended to `v2`'s `288` traces (`312` total).
  - **Metrics:** Router held-out top-1 **`80.82% → 92.30%` (`+11.48 pp`)**, `strict_pre` AUROC `0.9428` (`depth_acc` **`75.33%`**), `onset` AUROC **`0.9909`**, `Delphi` AUROC **`0.9957`**, and **`100.0%`** target routing on `HumanEval+` (`artemis`), `HumanEvalPack` (`hephaestus`), and `LCB v6` (`artemis`).

---

## 4. Dev / Calibration vs Reserved vs Official Evaluation Slices

| Purpose | Dataset & Upstream Repo | Exact Slice | Contamination Status |
| :--- | :--- | :--- | :--- |
| **Dev / Calibration Only** *(never gradient-trained)* | `openai/gsm8k` (`train`) | `[0:8]` to `[0:24]` | Tiny sanity slices only; `7,449`+ of `gsm8k_train` unused. |
| | `lukaemon/bbh` (`tracking_shuffled_objects_{5,7}`) | `[0:64]` | Disjoint from reserved `[64:164]`. |
| | `evalplus/mbppplus` | `[0:104]` | Historically used for early dev/harvest (never Loop SFT/RLVR); disjoint from reserved `[104:204]`. |
| | `pantheon_pool.jsonl` (`code_algo`, `code_swe`) | `code_dev48` (`24` + `24` unseen tail items) | Strictly zero-MBPP/HumanEval code-splice dev set. |
| **Reserved `n=400` 2×2 Suite (`32K`)** | `HuggingFaceH4/MATH-500` | `[0:100]` | 100% untouched by all training/dev. |
| | `openai/gsm8k` (`test`) | `[0:100]` | 100% untouched (zero-shot). |
| | `lukaemon/bbh` (`tracking_shuffled_objects_{5,7}`) | `[64:164]` | Strictly held-out slice. |
| | `evalplus/mbppplus` | `[104:204]` | Strictly held-out slice. |
| **Official External Leaderboards (`21,333` items across 9 benchmarks)** | `HuggingFaceH4/MATH-500` | Full `500` | 100% zero-overlap. |
| | `openai/gsm8k` (`test`) | Full `1,319` | 100% zero-overlap (and zero `gsm8k_train`!). |
| | `Maxwell-Jia/AIME_2024`, `MathArena/aime_2025`, `MathArena/aime_2026` | Full `30 + 30 + 30 = 90` | 100% zero-overlap. |
| | `evalplus/humanevalplus` | Full `164` | 100% zero-overlap (`v2` & `v2.1`). |
| | `bigcode/humanevalpack` (`python` HumanEvalFixDocs) | Full `164` | 100% zero-overlap (`v2` & `v2.1`). |
| | `livecodebench/code_generation_lite` (`test6.jsonl`, Jan–Apr 2025) | Full `test6` (`175`) | 100% zero-overlap (`v2` & `v2.1`; newest `v6` shard, `43` Easy / `52` Med / `80` Hard). |
| | `evalplus/mbppplus` | Full `378` | Evaluated separately (note `[0:104]` early dev disclosure). |
| | `TIGER-Lab/MMLU-Pro` (`test`) | Full `12,032` | 100% zero-overlap (`8K` chunks + `59`-item `16K` fairness rerun). |
| | `SaylorTwift/bbh` (`lm-eval` `bbh_cot_zeroshot`, 27 subtasks) | Full `6,511` | 100% zero-overlap (`v2.1`; `8K` chunks + `3`-item `16K` fairness rerun). |
