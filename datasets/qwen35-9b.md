# Dataset Manifest: `Qwen/Qwen3.5-9B`

Complete provenance, upstream sources, exact slices, quotas, and routing recipes for **`Qwen/Qwen3.5-9B`** (verifiable `pool9b` self-distillation & Dr.GRPO corpus, `Pantheon v2` 12-domain harvest, and **`Pantheon v2.1`** decontaminated docstring / bug-fix / concise-math augmentation).

Machine-readable spec: [`qwen35-9b.yaml`](qwen35-9b.yaml).

---

## 1. Verifiable `pool9b` Self-Distillation & RLVR Corpus (`5,737` Prompts)

Built with `seed = 42` and strict exact + 13-word shingle + entry-point decontamination against **all 11 evaluation benchmarks** (`15,810` indexed items, including `GPQA Diamond` hashed in memory only; **`surviving_eval_overlaps: 0`**).

### Upstream Sources, Filters & Audited Counts

| Upstream HF Repo | License | Exact Slice & Filtering Rules | Kept | Domain / Verifier |
| :--- | :--- | :--- | :---: | :--- |
| `EleutherAI/hendrycks_math` | MIT | `train-*.parquet`, **Levels 2–5 only** (`L3–5` weighted `1.0`, `L2` weighted `0.45`), boxed answer `<= 80` chars | `1,500` | `math` (`math_boxed`) |
| `AI-MO/NuminaMath-1.5` | Apache-2.0 | `data/*.parquet`, `problem_is_valid == "Yes"`, `question_type == "math-word-problem"`, English-only, strictly **excluding** `amc_aime`, `metamath`, `synthetic_math`, `cn_k12`, and proof-only answers. Allowed subsets (weighted): `olympiads` (`321`), `aops_forum` (`270`), `cn_contest` (`220`), `orca_math` (`140`), `inequalities` (`49`), `number_theory` | `1,000` | `math` (`math_boxed`) |
| `openai/gsm8k` | MIT | `main/train-*.parquet`, shuffled sample | `500` | `math` (`math_boxed`) |
| `TIGER-Lab/AceCode-87K` | Apache-2.0 | `data/*.parquet`, `>= 4` clean `assert` tests (capped to `16`), no file/network I/O, English-only, entry-point decontaminated (`oss` `566`, `evol` `561`, `bigcode_python_fns` `73`) | `1,200` | `code` (`python_assert`) |
| `likaixin/TACO-verified` | Apache-2.0 / MIT | **Strictly `date < 2024-01-01`** (pre-LCB v6), zero pictures, `>= 3` I/O tests (`<= 100 KB`), entry-point + 13-gram decontaminated (`codeforces` `618`, `codewars` `163`, `aizu` `79`, `codechef` `39`, `atcoder` `20`, `hackerrank` `10`, `hackerearth` `4`, `leetcode` `4`) | `937` | `code` (`taco_io`) |
| `allenai/ai2_arc` | CC-BY-SA-4.0 | `ARC-Challenge/train-*.parquet` (`5×` weight) + `ARC-Easy/train-*.parquet` (`1×` weight) → `600` `ARC-Challenge` | `600` | `science_mcq` (`mcq_letter`) |
| **Total `pool9b`** | — | **0 surviving overlaps across all 11 eval benchmarks** | **`5,737`** | `3,000` math · `2,137` code · `600` science MCQ |

**Audited Decontamination Drops (Examples):** `131` `TACO ↔ LCB v6` 13-gram collisions, `23` `AceCode ↔ HumanEval+` entry-point collisions, `6` `AceCode ↔ MBPP+` entry-point collisions, `21` `hendrycks_math ↔ MMLU-Pro` overlaps, `17` `hendrycks_math ↔ MATH-500` overlaps, `18` `AIME 24/25` shingle overlaps — **all removed prior to training**.

---

## 2. `Pantheon v2` 12-Domain Base Harvest (`9B`)

- **Prompt Source:** The same strictly disjoint 12-domain **`pantheon_pool.jsonl` (`5,200` prompts)** documented in [`qwen35-0.8b.md`](qwen35-0.8b.md) (zero overlap with `pool9b` or eval benchmarks).
- **Per-Domain Harvest Quotas (`pantheon9b.py harvest`):**
  - **Deep reasoning domains (`apollo`, `artemis`, `hephaestus`, `athena`):** `n_deep = 24` traces/domain, adaptive cap `min_cap = 1,024`, `max_cap = 4,096`, `pilot_n = 6`, `cap_mult = 2.0`, `min_unit_tokens = 16`.
  - **Other 8 domains (`demeter`, `hestia`, `hermes`, `zeus`, `dionysus`, `aphrodite`, `hera`, `poseidon`):** `n_fast = 16` traces/domain, same adaptive cap rules.
- **Training Split:** `75%` train / `25%` val (`--val-frac 0.25`), `epochs_olympus = 18`, `epochs_spec = 12`, `epochs_done = 18`, `depth_loss_weight = 0.25`.

---

## 3. `Pantheon v2.1` Augmentation: Fixing OOD Code & Concise-Math Routing

To eliminate OOD misrouting of docstring-completion (`HumanEval+`), bug-fix (`HumanEvalPack`), and concise arithmetic (`GSM8K`) prompts **without touching a single benchmark item**, `v2.1` synthesizes augmented prompts exclusively from already-decontaminated `pool9b` + its matching 9B completions (`seed = 20261209`, explicitly excluding any prompt mentioning `"humaneval"` or `"mbpp"`):

### Augmentation Recipes & Exact Routing Destinations

| Target Expert (`Domain`) | Source Slice | Exact Prompt Transformation | Count | Where Used (`v2.1`) |
| :--- | :--- | :--- | :---: | :--- |
| **`artemis` (`code_algo`)** | First half of clean AST-parsed `python_assert` functions from `pool9b` (`AceCode-87K`) | **3 styles:** `60` fenced docstring-completion (`Complete the following Python function...`), `45` bare docstring stubs (`def ...:\n    """..."""`), `45` spec + `assert` TDD blocks | `150` | **Both** trace harvesting (`+artemis` code-struct traces) **and** router anchor refit (`150` aug + `150` `Dolci` prose = `300`) |
| **`hephaestus` (`code_swe`)** | Disjoint second half of clean AST-parsed `python_assert` functions from `pool9b` (`AceCode-87K`) | Single syntactic-valid semantic bug injected via AST/regex mutation (`<= ↔ <`, `+1 ↔ -1`, `== ↔ !=`, `and ↔ or`, `max ↔ min`, `range(1,) ↔ range(0,)`) wrapped in 3 bug-fix templates (`bugfix_docstring` & `bugfix_doc_assert`) | `150` | **Router anchor refit ONLY** (`150` aug + `150` `Nemotron Code` = `300`). *Excluded from trace labeling because `\bbug\b` in bug-fix prompts triggers false-positive lexical contradiction labels; trace-level `hephaestus` keeps clean Nemotron Code synthesis traces.* |
| **`apollo` (`math`)** | `pool9b` (`gsm8k_train`, `hendrycks_math`, `numina:orca_math`) | Concise word-problem formatting (`####` for `gsm8k_train`, `\boxed{...}` for `hendrycks`/`orca_math`) so concise grade-school math stops misrouting to `hermes` | `140` | **Both** expanded `apollo` trace shards (`s0`, `s1`) **and** router anchor refit (`140` aug + `160` `pantheon_pool` math = `300`) |
| **Other 9 Domains** | `pantheon_pool.jsonl` | Unchanged (`<= 300` prompts/domain for balanced 12-way router refit; original `v2` harvested feature traces symlinked) | `<= 300` each | Balanced 12-domain router refit (`pantheon_router_pool_aug.jsonl`) |

---

## 3b. `768 GDNHeadGates` & Surgical `Pantheon v2.2` Router Refit (`TACO-verified`)

Two targeted upgrades sit on top of `v2.1` to produce the final release GGUF (`qwen35-9b-pantheon-v2_2-gates-p45.gguf`, `34.26 MiB`, `547` tensors, `pre_thr = 0.45 / onset_thr = 0.50`):

1. **Per-Head GDN Carryover Gates (`24 × 32 = 768` params):** Learned per-head norm-preserving blend gates trained on held-out `9B` rewind trajectories (`val_best_nll = 0.7429`, outperforming all fixed blend scalars: `hard_0.00 = 1.1116`, `u_0.50 = 0.9148`, `u_0.85 = 0.7841`, `full_1.00 = 0.7454`; mean `α = 0.602`, range `0.016–0.986`).
2. **Surgical `Olympus v2.2` Competitive-Coding Router Refit (`scripts/refit_router_v22_9b.py`):**
   - **Why:** `v2.1` routed `169/175` `LiveCodeBench v6` competitive programming prompts to `athena` (only `4` to `artemis`). Re-training from scratch on `0.8B`'s math-olympiad-only pool flipped `GSM8K`/`MATH-500` on `9B`.
   - **Recipe:** Warm-start from `v2.1`'s trained router on `3,579` anchors, L2-anchored at `λ = 10.0` to `v2.1` (`lr = 1e-3`, `120` steps). The anchor pool adds **`90` decontaminated pre-2024 `likaixin/TACO-verified` competitive coding prompts** (`50` stdin/stdout + `40` functional starter-code from `pool9b.jsonl`) to `artemis` on top of `v2.1`'s pool.
   - **Result:** Held-out router top-1 reached **`97.91%`** (`n_val = 716`, `100%` recall on `artemis`/`hephaestus`/`demeter`/`hestia`/`hermes`). Only the **`6` decoupled `float32` router tensors** (`strict_pre/onset` `router_norm`, `router.weight`, `router.bias`) were patched in the GGUF while all **`541` remaining tensors stayed bit-exact frozen**.
   - **9-Suite Routing Audit (`v2.1 → v2.2`):** `LiveCodeBench v6` jumped `4/175 → 175/175 artemis (100.0%)` with **`0` routing flips (`0.0%`)** across `HumanEval+` (`164`), `HumanEvalFix` (`164`), `MBPP+` (`378`), `GSM8K` (`200`), `MATH-500` (`200`), and `AIME 24/25/26` (`90`).

---

## 4. 9B Evaluation Battery (`eval9b.py`)

All 11 evaluation sets remain **100% strictly held out** from `pool9b`, `pantheon_pool.jsonl`, and `v2.1` augmentations:
- `AIME 2024` (`30`), `AIME 2025` (`30`), `AIME 2026` (`30`)
- `MATH-500` (`500`), `GSM8K test` (`1,319`)
- `HumanEval+` (`164`), `HumanEvalPack` (`164`), `MBPP+` (`378`), `LiveCodeBench v6` (`test6.jsonl`, Jan–Apr 2025, `175` newest `v6` items)
- `MMLU-Pro` (stratified `500` canary + full `12,032`)
- `LongBench-v2` (long-context stress evaluation)
- `GPQA Diamond` (`198`, strictly quarantined during decontamination and evaluation)
