# Experiment Logline: Prototype to Production (Positives & Clean Negatives)

This logline documents the end-to-end empirical progression of **Pantheon v2 + Delphi (`10.69 MiB`, `2.79M` params)** and companion **Recurrent Latent Looping (`+Loop`, `10.00 MiB`, `2.62M` params)** on a **100% frozen `Qwen/Qwen3.5-0.8B`** backbone (native C++ `llama.cpp` Vulkan BF16, full `f16` KV cache, zero expert skipping, strict closed-think grading).

Importantly, this log records **both what worked and what failed**, along with exact methodology and numbers for every rejected branch. Clean negatives narrow the design space just as much as positive wins.

---

## 1. Chronological Progression (Positives & Adopted Changes)

![2x2 Factorial Accuracy and KV Efficiency](assets/factorial_2x2_and_kv.png)

### Stage 0 — Baseline Collapse (`Col 1 Pure Base`, `n=400`, `32K`)
- **Setup:** Stock `Qwen3.5-0.8B` BF16 in official HF thinking mode (`MATH/GSM8K/BBH-TSO`: `t=1.0, top_p=0.95, top_k=20, pp=1.5`; `MBPP+`: `t=0.6, pp=0.0`), strict closed-think (`</think>` required), `32,768` token cap on the reserved `n=400` (`4 × 100`) suite (`MATH-500 [0:100]`, `GSM8K test [0:100]`, `BBH-TSO [64:164]` (`tracking_shuffled_objects` 5 & 7), `MBPP+ [104:204]`).
- **Result:** **`22.75%` macro (`91/400`)** — `MATH-500 7%`, `GSM8K 14%`, `BBH 42%`, `MBPP+ 28%`; only `33.8%` closed, mean KV **`25,240` tokens**.
- **Worse than `2K` non-thinking (`32.00%`, `128/400`, `1,020` KV):** Stock `0.8B` traps itself in severe `<think>` repetition doomloops (`90%` unclosed on `MATH-500`).
- **External parity check:** Independent H200 vLLM benchmarks of stock `Qwen3.5-0.8B` (`32K`) report `7.9%` `MATH-500` and `13.8%` `GSM8K`, matching our Vulkan BF16 `Col 1` (`7.0%` / `14.0%`) within `0.2–0.9 pp`.

### Stage 1 — Standalone Pantheon v2 + Delphi (`Col 3`, `n=400`, `32K`)
- **Change:** Attached `qwen35-0.8b-pantheon-v2.gguf` (`10.69 MiB`, `2.79M` params) to untouched stock `0.8B` (no `+Loop`).
- **Result:** **`32.00%` macro (`128/400`, `+9.25 pp`)** — `MATH-500 19% (+12)`, `GSM8K 30% (+16)`, `BBH 58% (+16)`, `MBPP+ 21% (-7)`; closure `45.0%`, mean KV `22,465` (`-11%`).
- **Signal:** Delphi closures hit **`81.1%` precision** on stock base (`100%` `MATH-500`, `94.2%` `BBH`, `83.3%` `GSM8K`). `MBPP+` dropped `-7 pp` because unguarded flat prose rewinds broke code synthesis — directly motivating the `artemis`/`hephaestus` Delphi-only default and later structural code splicing.

### Stage 2 — 2×2 Factorial (`Col 2 +Loop` vs `Col 4 Combined`, `t=0.0`, `n=400`, `32K`)
- **Change:** Combined `qwen35-0.8b-loop-shared-gdn.gguf` (`10.00 MiB`, `2.62M` params, `T=4, halt=0.92, skip=0.95`) with `Pantheon v2 + Delphi`, deterministic greedy `t=0.0`.
- **Result:**
  - **`Col 2 (+Loop)`:** **`47.50%` (`190/400`, `+24.75 pp` vs Base)** — `MATH 43%`, `GSM8K 62%`, `BBH 60%`, `MBPP+ 25%`; `77.5%` cl; KV `7,897` (`-69%`).
  - **`Col 4 (+Loop + Pantheon v2 + Delphi)`:** **`47.50%` (`190/400`)** — `MATH 43%`, `GSM8K 62%`, `BBH 59%`, `MBPP+ 26%`; **`81.8%` cl**, mean KV **`6,501` (`-74%` vs Base, `-18%` vs Loop)**, mean `total_fwd 6,683` (`-15%` vs Loop).
- **Direct Delphi value on `Col 4`:** On the exact `158` items closed by Delphi, `Col 4` beat `Col 2` Loop-only **`85/158` vs `77/158` (`+8` items)** at **`-81%` KV (`865` vs `4,592` tok)**!

### Stage 3 — Temperature Sweep (`t=0.0 / 0.4 / 0.6`, `n=400 × 3`) & Thermal Crossover Discovery
- **Setup:** Evaluated `Col 4` at uniform `t=0.4` and `t=0.6` across all `400` items.
- **Result:**
  - `t=0.4`: `47.25%` (`MATH 44, GSM8K 58, BBH 51, MBPP+ 36`), `90.5%` cl, KV `3,922` (`-40%` vs `t=0.0`).
  - `t=0.6`: `43.25%` (`MATH 37, GSM8K 55, BBH 47, MBPP+ 34`), `97.2%` cl, KV `2,102` (`-68%` vs `t=0.0`).
- **Key Discovery (Domain × Rewind Thermal Law):**
  - On `apollo`/`athena`, uniform heating (`t=0.4`) **hurt `rw=0` by `-11.9 to -13.0 pp`** and `rw=1–2` by `0 to -2.9 pp` (at `t=0.6`, `rw=1–2` crashed **`-18.0 pp`**!).
  - Yet on stuck multi-rewind chains (`rw >= 3`), heating **boosted solve rate `+17.0 pp` (`apollo`) and `+57.1 pp` (`athena`)** by breaking deterministic greedy attractors.
- **Decision:** Rejected uniform heating; designed **rewind-triggered dynamic temperature escalation** (`step` + cooloff).

### Stage 4 — Native Vulkan Speedups Merged (`loop-9b-v2` kernels)
- **Change:** Merged on-GPU batched GDN snapshot pool, cached split-phase decode graphs, FP16 loop weights, 9-op zero-intermediate `recr_feat_gpu` (`288 B/tok`), F16C L3-resident Pantheon weights, 4-thread OpenMP, skip outside `<think>`, and direct greedy argmax.
- **Measured `0.8B` throughput gain:**
  - `14600KF + RTX 4070 Ti`: `91 → 145–149 fwd/s` (`+57%`)
  - `1920X + R9700`: `133–148 fwd/s`
  - `1920X + RX Vega`: `~40 → 78–85 fwd/s` (`~2×`)
  - `1920X + RX 480`: `31.4 → 58–61 fwd/s` (`~1.9×`)

### Stage 5 — Rewind-Temp Cooloff A/B on `rw50` (Zero-MBPP Dev Slice, `32K`)
- **Setup:** 50 rewind-active dev items (`0` MBPP+ overlap) on `1920X + RX Vega`.
- **Arms:**
  - `Arm 1 (ctrl t=0.0)`: `21/50` (`42.0%`), `82%` cl, `6,431` KV, `6,916` fwd, `2.54` rw.
  - `Arm 2 (step1: 0.1→0.2→0.4 + 1.5× cooloff)`: `21/50` (`42.0%`, `+5/-5` churn), `84%` cl, `5,838` KV.
  - **`Arm 3 (step2: rw=1 stays 0.0; rw=2→0.1, 3→0.2, 4+→0.4 + 1.5× cooloff)`:** **`23/50 (46.0%, +2 wins / 0 losses!)`**, `rw=0..1` 100% bit-exact untouched, **`rw >= 2` (`n=26`) jumped `42.3% → 50.0% (+7.7 pp)`**, lower `total_fwd` (`6,824` vs `6,916`), only `268.7` heated tok/item (`4%`).
- **Adopted:** `Arm 3` (`--rw-temp-mode step --rw-temp-val 0.4 --rw-temp-step-offset 1 --rw-temp-cooloff-mult 1.5 --rw-temp-cool-after-think`).

### Stage 6 — Code-Aware Structural `BoundaryStack` & Deferred Splice A/B (`code_dev48`, `8K`)
- **Setup:** 48 strictly decontaminated coding items (`24` unseen `code_algo` + `24` unseen `code_swe` from `pantheon_pool.jsonl`, zero MBPP+/HumanEval overlap) on `14600KF + RTX 4070 Ti`.
- **Arms:**
  - `arm1_norw` (`max_rw=0`): `25/48` (`52.1%`, `algo 17/24`, `swe 8/24`), `22` valid PyAST, `4,462` KV, `4,462` fwd.
  - `arm6_code_splice` (pre-code rewinds + splice): `26/48` (`54.2%`, `algo 15/24`, `swe 11/24`), `23` PyAST, `4,099` KV, `4,336` fwd, `10` splices.
  - **`arm7_splice_only` (`--code-splice-only --code-strict-guard --code-max-rewinds 4 --code-rewind-alpha 1.0`):** **`26/48 (54.2%, +1 rescue / 0 losses!)`** (`algo 17/24`, `swe 9/24`), **`23` valid PyAST**, `4,294` KV, **`4,321` `total_fwd` (lowest of all 7 arms!)**, `8` clean `code_splice` swaps (`7/7` spliced items strictly lower KV than `norw`, `6/6` closed valid PyAST).
- **Adopted:** `arm7_splice_only`.

### Stage 7 — Full `n=400` Validation of Combined `Col 4 v2` (`32K`)
- **Setup:** Combined Stage 5 + Stage 6 production config across the full reserved `n=400` suite (`14600KF + RTX 4070 Ti`, `1920X + R9700 × 2`, `1920X + RX Vega`).
- **Result — New All-Time High Macro Score (`48.50%`, `194/400`):**
  - **`MATH-500`:** **`44%`** (`+1 pp`, tied ATH; `+5/-4` paired)
  - **`GSM8K`:** **`64%`** (**`+2 pp`**, new ATH; `94%` cl; **`-21.4%` KV** `2,961 → 2,326`)
  - **`BBH-TSO`:** **`61%`** (**`+2 pp`**, new ATH; **`100%` cl**; **`-36.9%` KV** `863 → 545`; `+2/-0` paired)
  - **`MBPP+`:** `25%` (`-1 pp` vs Ti `26%`; `code_splice` was `+1/-1` neutral; `-1` was `rw=0` cross-GPU tie-break noise)
- **Out-of-Sample Proof of the Rewind Thermal Law (`n=400` paired vs `Col 4 t=0.0`):**
  - `base rw=0` (`n=253`): `48.2% → 47.8%` (`+3/-4`, net `-1`)
  - `base rw=1` (`n=61`): **`52.5% → 52.5%` (`+1/-1`, net `0`)**
  - **`base rw >= 2` (`n=86`):** **`41.9% → 47.7%` (`+5.8 pp`, `+10 wins / -5 losses`)!**

### Stage 8 — `16K` Cap Sensitivity Audit (`1,200` Traces)
- **Audit:** Tested `4K / 8K / 12K / 16K / 24K / 32K` cutoffs across all `1,200` `32K` traces (`Col 4 v2`, `Col 4 t=0.0`, `Col 2 +Loop`).
- **Result:** **`0 / 1,200` correct items lost at `16K` (or even `8K`!)** — longest correct trace across all `1,200` runs was `2,623` KV tokens (`3,504` `total_fwd`); longest closed trace (right or wrong) was `7,270` KV tokens. Every trace exceeding `8K` was an unrecoverable doomloop.
- **Adopted:** **`16K` (`16,384` max new tokens, `-c 20480`)** for official external leaderboards (`-45%` total compute, `1.8×` faster, zero accuracy loss).

### Stage 9 — Complete Official External Leaderboard Suite (`Col 4 v2`, 8 Benchmarks)
All 8 original external leaderboards completed across `14600KF + RTX 4070 Ti`, `1920X + RX Vega`, and `1920X + RX 480`:
- **`MATH-500` (`500`, `16K`):** **`42.40%` (`212/500`)** (`63.0%` cl, `6,633` KV — beats stock `Qwen3.5-2B` `30.8%` and is `3.3×` shorter than WSP `21.7K`; `[0:100]` `47%` with `math_verify`; L1 `72.1%`, L2 `61.1%`, L3 `58.1%`, L4 `33.6%`, L5 `16.4%`). `100%` of the `185` unclosed items were verbatim loops (`87.6%`), circular loops (`2.7%`), or incrementing counters (`9.7%`).
- **`GSM8K test` (`1,319`, `16K`):** **`59.29%` (`782/1,319`)** (`92.4%` cl, `1,643` KV — **100% zero-shot transfer**, zero `gsm8k_train` used; beats stock `Qwen3.5-2B` `58.98%`).
- **`MMLU-Pro` (`12,032`, 0-shot pass@1, strict closed-think):** **`32.41%` (`3,899/12,032`)**, `68.33%` cl, `3,620` avg KV (run in `8K` chunks plus a `59`-item `16K` fairness rerun). Auditing all `2,961` unclosed `8K` items showed `98.0%` were verbatim/counter loops; rerunning all `59` non-loop candidates at `16K` closed `6` and added `+3` correct (`+0.03 pp`).
  - *Baseline note:* Standard `MMLU-Pro` is officially **5-shot CoT**, whereas our run is strictly **0-shot pass@1** — so it is not directly comparable to 5-shot figures like the HF card's `42.3%`, and the `29.7%` reference is non-thinking; independent studies like [Weight Space Programming](https://www.freecodecamp.org/news/weight-space-programming-explained/) document severe stock `0.8B` thinking collapse.
  - *Full 14-domain breakdown:* `biology` `52.02%`, `math` `45.00%`, `chemistry` `39.93%`, `physics` `39.03%`, `psychology` `38.10%`, `economics` `37.68%`, `business` `36.88%`, `computer science` `29.76%`, `health` `28.85%`, `other` `26.41%`, `philosophy` `19.84%`, `history` `18.11%`, `engineering` `13.73%`, `law` `12.99%`.
- **`MBPP` / `MBPP+` (`378`, `16K`):** **`29.37%` (`111/378`)** base / **`24.87%` (`94/378`)** EvalPlus (`65.9%` cl, `6,128` KV, `78` splices, `97.4%` `artemis`) — beats stock `0.8B` on both (`17.40%` / `24.07%`) and stock `2B` on MBPP (`23.40%`).
- **`LiveCodeBench v6` (`test6.jsonl`, `2025-01-04` to `2025-04-06`, `175` items, `16K`):** **`7.43%` (`13/175`)** — **`30.23%` Easy (`13/43`)**, `0.00%` Medium (`0/52`), `0.00%` Hard (`0/80`) — a **`3.5×–7×` jump over stock `Qwen3.5-0.8B` (`1–2%`)**. *(Intentionally scoped to the newest `test6.jsonl` shard — `45.7%` Hard — rather than the wider `454`-problem leaderboard window or `1,055`-problem cumulative `v1–v6` set to minimize base-model contamination risk.)*
- **`HumanEval+` (`164`, `16K`, EvalPlus):** **`23.17%` (`38/164`)** (base `25.00%`) — beats stock `0.8B` (`14.0%` think / `16.0%` non-think) and weight-edited WSP (`22.7%`), while routing `99.4%` (`163/164`) to `athena`.
- **`HumanEvalPack` (`164`, `16K`, HumanEvalFix-Python):** `12.20%` (`20/164`) overall (`80.5%` `athena`, `19.5%` `artemis`).
- **`AIME 24/25/26` (`90`, `16K`):** `0.00%` (`0/90`) — clean `0.8B` capacity ceiling (`83.3%` doomloops, `16.7%` clean closures with wrong answers).

### Stage 10 — `Pantheon v2.1` Router Refresh, Bare-`\bbug\b` Fix & Full 27-Subtask `BBH` (`6,511`)
- **Upgrade (`14.9 min` on `14600KF + RTX 4070 Ti`, same `10.69 MiB` GGUF, `0` `gsm8k_train`, `0` eval overlap):**
  - Expanded 12-way router training to **`3,567` decontaminated prompt anchors** and harvested `24` `artemis_aug` traces (`hephaestus_aug` kept router-only). The router anchor pool combines `pantheon_pool.jsonl` with `130` `artemis_aug` docstring/bare/TDD prompts, `90` pre-2024 `TACO-verified` competitive stdin/starter prompts, and `87` `hephaestus_aug` bug-fix prompts, using a balanced ~`17%` system-header rate across non-code domains.
  - Removed bare `|bug` from `CONTRADICTION_PATTERNS` and C++ `detect_strict_contradiction` / `is_benign_design_question` (`86.0%` of `HumanEvalPack` traces mention `"bug"` when paraphrasing the prompt) and enabled `-march=native` + `OpenMP` on `llama-pantheon.cpp` (`145–155 fwd/s` on RTX 4070 Ti).
  - **Metrics (`v2 → v2.1`):** 12-way router held-out top-1 **`80.82% → 92.30%` (`+11.48 pp`)**, `strict_pre` AUROC `0.9428` (`depth_acc` **`75.33%`**), `onset` AUROC **`0.9909`**, `Delphi` AUROC **`0.9957`**. Target routing jumped to **`100.0%`** on `HumanEval+` (`164/164` `artemis`), **`100.0%`** on `HumanEvalPack` (`164/164` `hephaestus`), **`100.0%`** on `LCB v6` (`175/175` `artemis`), `98%` on `MBPP+`, and `92%` on zero-shot `GSM8K`.
- **Full 27-Subtask `BBH` (`6,511 / 6,511`, official `lm-eval` `bbh_cot_zeroshot`, `8K` + `3`-item `16K` fairness rerun where `0/3` closed):**
  - **`47.26%` micro (`3,077/6,511`) / `47.73%` 27-subtask macro**, **`80.9%` closed**, **`1,938` mean KV tokens**!
  - Standouts on a frozen `0.8B` backbone: `multistep_arithmetic_two` **`92.40%`** (`602` KV), `boolean_expressions` **`84.40%`** (`671` KV), `penguins_in_a_table` **`80.14%`** (`520` KV), `logical_deduction_three_objects` **`70.80%`** (`431` KV), `object_counting` **`67.20%`** (`246` KV), `tracking_shuffled_objects_seven` **`65.60%`**, `tracking_shuffled_objects_five` **`65.20%`**, `navigate` **`64.00%`**, `web_of_lies` **`61.20%`**.
- **Code Re-Eval (`v2` vs `v2.1` — Mixed-Skill Diagnostic, see N11 below):**
  - `HumanEval+` (`164`): `23.17%` (`v2`, `athena`) → `17.68%` (`v2.1`, `100% artemis`) — disjoint paired wins **`16` `athena`-only vs `7` `artemis`-only** (union **`45/164 = 27.4%`**).
  - `HumanEvalPack` (`164`): `12.20%` (`v2`) → **`12.20%`** (`v2.1`, `100% hephaestus`, `0.0` heat) — exact tie with symmetric disjoint wins **`6` `v2`-only vs `6` `v2.1`-only** (union **`26/164 = 15.85%`**).
  - `LiveCodeBench v6` (`175`): `7.43%` (`v2`) → **`7.43%`** (`v2.1`, `100% artemis`, `0.0` heat) — exact tie (`13/43 = 30.2%` Easy, `12` both / `1` vs `1`).

---

## 2. Clean Negatives: What Was Attempted, Failed, and Rejected (With Methodology)

![Rewind x Temperature Crossover and Code Routing Diagnostic](assets/rewind_thermal_crossover.png)

Recording these explicitly so nobody wastes compute repeating dead ends:

| # | Attempted Idea | Methodology & Exact Evidence | Why Rejected / Lesson Learned |
| :---: | :--- | :--- | :--- |
| **N1** | **Two-Way Delphi Veto (`--delphi-veto-thr 0.25`)** | Logged `close_delphi_prob` on natural `</think>` emissions and tested vetoing natural closures when Delphi probability was low (`1920X + RX Vega`, `n=13` early stop). | **`0 / 13` veto triggers.** Diagnostic audit showed `close_delphi_prob` saturates at **`0.94–0.99` on `100%` (`29/29`) of natural `</think>` closures — right AND wrong.** Delphi detects syntactic wrap-up readiness, not factual correctness. A true correctness skeptic requires a separately trained outcome-verifier probe. |
| **N2** | **Baseline Heating on `artemis` (`--rw-temp-mode pantheon`, `T = 0.1 → 0.5`)** | Tested domain-specific baseline temperature from token `0` on `artemis` (`dev24`, `96` items/step on `14600KF + RTX 4070 Ti`, aborted after `T=0.3`). | **Monotonic degradation on `mbpp_dev`:** `13/24 (T=0.0) → 12/24 (T=0.1) → 10/24 (T=0.2) → 6/22 (T=0.3)`. Early token-0 randomness introduces variable/syntax drift before any stall occurs. Temperature must stay `0.0` until an actual multi-rewind stall (`rw >= 2`). |
| **N3** | **Uniform Static Heating (`t = 0.4` / `t = 0.6` everywhere)** | Full `n=400` sweep (`Col 4` at `t=0.0`, `0.4`, `0.6`). | While `t=0.4` gave `+10 pp` on `MBPP+` and `-40%` KV, it **hurt `GSM8K` `-4 pp` (`-7` at `0.6`) and `BBH` `-8 pp` (`-12` at `0.6`)**, collapsing `rw=0` by `-12 pp` and `rw=1–2` by `-18 pp` (`t=0.6`). Replaced by `step2 + 1.5× cooloff` which protects `rw=0..1` while keeping the `rw >= 2` rescue. |
| **N4** | **Flat `\n` Checkpoints + Unguarded Lexical Rewinds on Code** | Audited `Qwen3.5-0.8B` code `<think>` traces + `Col 3` `MBPP+` (`28% → 21%`) + `code_dev48` ablations. | `98.4%` of code traces emit unfenced inline Python (`def ...:\n    ...`), causing **`18.5%` of flat `\n` checkpoints to land mid-function**; Qwen's `"Wait, but how/what..."` forward-design idiom triggered false-positive rewinds; `α = 0.85` GDN carry-over caused `4×` identical `code_entry` echo loops. Fixed via `CodeBlockTracker`, `--code-strict-guard`, `--code-rewind-alpha 1.0`, and `--code-splice-only`. |
| **N5** | **Bypassing `min_unit_tokens` on `CP_PROSE_PARA` (`gap >= 4`)** | Structural `BoundaryStack` v2 early arm (`arm4` vs `arm2` on `code_dev48`, `14600KF + RTX 4070 Ti`). | Dropped `code_dev48` from `24/48` to **`21/48` (`-3` closures)** because dense prose checkpoints shrank `head_depth` rewind spans to just a few tokens. Fixed by bypassing `min_unit_tokens` **strictly on `CP_CODE_EXIT`**, immediately recovering `+3` closures (`arm5` `24/48`) and unlocking `arm7` (`26/48`). |
| **N6** | **Step-1 Escalation (Heating on `rw = 1`)** | `Arm 2` (`rw=1 → 0.1`) vs `Arm 3` (`rw=1 → 0.0`, `rw=2 → 0.1`) on `rw50` (`32K`, `1920X + RX Vega`). | `Arm 2` produced `21/50` (`+5 / -5`, net `0`, high churn), whereas `Arm 3` (`--rw-temp-step-offset 1`) produced **`23/50` (`+2 / -0`, zero regressions!)**. Single rewinds already succeed cleanly at greedy `0.0`; only `rw >= 2` needs thermal escape. |
| **N7** | **Zero-Shot Plug-In on Weight-Edited `WSP` Checkpoint** | Swapped `-m` to `RikiyaT/Qwen3.5-0.8B-weight-space-programming` (`0.016%` edited weights) with untouched `0.8B` sidecars (`n=100` `MATH-500` & `GSM8K`, `14600KF + RTX 4070 Ti`). | Mixed result: boosted `MATH-500` to **`45.0%` (`+2 pp`, `89%` cl, `3.6×` smaller KV than WSP standalone: `5,996` vs `21.7K`)**, **but dropped `GSM8K` `-7 pp` (`62% → 55%`)** due to latent loop misalignment on edited weights. Confirms clean standalone release belongs on untouched stock `Qwen3.5-0.8B`. |
| **N8** | **OOD Code Prompt Routing (Docstrings & Bug-Fix Blocks in `v2`)** | Official `16K` runs on `HumanEval+` (`164`) and `HumanEvalPack` (`164`) using `v2` router trained only on prose-style coding prompts. | `163/164` (`99.4%`) of `HumanEval+` and `132/164` (`80.5%`) of `HumanEvalPack` misrouted to `athena` (`eff_max_rw = 8`, zero `--code-splice-only` protection). On `HumanEval+`, `rw <= 1` passed **`40.0%` (`20/50`)** while `rw >= 2` crashed to **`15.8%` (`18/114`)**; on `HumanEvalPack`, `artemis` passed **`21.9%`** vs `athena` **`9.8%`**. Directly motivated the `v2.1` decontaminated docstring/bug-fix router augmentation. |
| **N9** | **Bug-Fix Prompts in Trace-Level `hephaestus` Labeling** | Audited `9B` `v2.1` code-aug trace harvesting on bug-fix prompts (`"Find and fix the bug..."`). | Lexical `CONTRADICTION_PATTERNS` (`\bbug\b`) fired false-positive backtrack labels whenever the model described the prompt's bug instead of its own mistake. Fix: include bug-fix prompts in **router anchor training** only, while keeping trace-level `hephaestus` supervision on clean synthesis traces. |
| **N10** | **Cross-GPU Greedy Tie-Break Sensitivity on Tiny `n=24` Slices** | Compared identical greedy `t=0.0` runs on NVIDIA Vulkan (`cooperative_matrix2`) vs AMD RADV (`RX Vega` / `R9700`). | Small `n=24` slices exhibit `~±2` item tie-break flips across Vulkan GPU vendors at greedy `t=0.0`. All small dev ablations must run **same-GPU**; cross-GPU comparisons are only valid on `n >= 100` sets. |
| **N11** | **Prompt-Level Single-God Routing on Mixed-Skill `0.8B` Code Benchmarks (`v2.1` vs `v2`)** | Re-ran `HumanEval+`, `HumanEvalPack`, and `LCB v6` (`16K`) after `v2.1` fixed code routing to `100%` `artemis`/`hephaestus` + bare-`bug` fix. | Unlike **`9B`** (which jumped to `85.98%` `HumanEval+` and `92.68%` `HumanEvalPack` because it carries pre-code planning solo), **`0.8B` frequently enters pre-code prose loops before writing code**. Suppressing pre-code rewinds via `--code-splice-only` caused disjoint hits/misses: `HumanEval+` (`16` `athena`-only wins where `14/16` went unclosed under `artemis`, vs `7` `artemis`-only wins rescuing `15K+` thrash; union **`27.4%`**) and `HumanEvalPack` (`6` vs `6`, union **`15.85%`**). Proves single-god prompt routing is too coarse for mixed logic+code workloads at `0.8B` scale; both `v2` and `v2.1` are reported transparently. |

---

## 3. Three Prototype Limitations & Core Thesis Assessment

Three clear limitations remain in this prototype — **none are fundamental to the mechanism; all three are data-structuring and training-regime issues**:

1. **Pre-Selected Domains & Single-God Prompt Routing (A Priori Taxonomy):**
   - The 12 Dodekatheon domains were chosen a priori by expected topic similarity and assigned once per prompt rather than dynamically per reasoning phase.
   - Our `v2` (`athena` logic) vs `v2.1` (`artemis`/`hephaestus` code) paired ablations on `0.8B` provide direct empirical evidence of this ceiling on mixed-skill tasks (`HumanEval+`: `16` `athena`-only vs `7` `artemis`-only; `HumanEvalPack`: `6` vs `6`): `0.8B` cannot carry pre-code algorithmic planning unaided when `artemis` disables prose rewinds. On `9B`, the stronger backbone pushes this exact same ceiling all the way out to `LiveCodeBench v6` Medium (`51.9%` vs. matched stock `t=0.6` `59.6%`, even as `9B-Bicameral` wins overall `49.14%` vs. `48.00%` and `100.0%` vs. `90.7%` Easy at `−40.3%` median tokens).
   - Two clean paths address mixed workloads without altering standard single-turn benchmarks: (a) **multi-round / agentic production pipelines today** where `athena` solves the algorithmic logic first and `artemis`/`hephaestus` synthesizes or repairs the code in a second pass so each step stays domain-specific, and (b) **structural intra-trace phase separation** in the next generation so logic-phase and code-phase rewinds switch cleanly within one trace.
2. **Code Rewinds (Post-Hoc Structural Patch):**
   - Deferred code-block splicing (`--code-splice-only --code-strict-guard`) was engineered post-training to accommodate how `Qwen3.5` drafts incremental code refinements inside `<think>` using the same discourse cues as prose backtracking.
   - A native code-domain solution requires code-specific lexical/grammatical rewind units baked directly into data preparation and training.
3. **Temperature Gradients (Post-Hoc Attractor Escape):**
   - Rewind-triggered temperature escalation (`step2 + 1.5× cooloff`) was added post-hoc to break deterministic attractors under high rewind pressure (`rw >= 2`).
   - It is a blunt instrument: clearly a net win (`+5.8 pp` on `rw >= 2` at `n=400`, lifting macro to `48.50%`), but still trades off a few cases where pure greedy `t=0.0` found a clean path.

### Core Thesis Verdict

- **If thinking, does substantially better:** `+25.75 pp` macro over raw `32K` thinking (`22.75% → 48.50%`), `3.5–7×` on `LiveCodeBench v6`, beating both stock and weight-edited WSP on `HumanEval+`.
- **Trails specialized single-domain fine-tunes while staying general & plug-in:** Zero backbone weights touched (`20.7 MiB` sidecars), trivially scalable to larger backbones (`9B`+) without full-model retraining or checkpoint redistribution.
- **Cannot conjure knowledge the frozen backbone lacks:** Cleanly bounded by `AIME` (`0%`) and the `0.8B` `MATH-500` ceiling (`42.4%`).
- **Delivers massive context & KV cache savings in every regime:** `-74%` KV vs raw thinking base, `3.3×` shorter than WSP on `MATH-500`, `545` tokens on `61%` `BBH-TSO` (`100%` closed).

The core thesis — **rewinding KV to excise polluting branches while carrying residual context forward through the GDN recurrent state** — delivers a consistent, clean signal without the forgetfulness of naive truncation or the stuck looping of append-only thinking.
