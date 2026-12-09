# Pantheon & Companion Loop Dataset Manifests

This directory documents the **exact upstream public datasets, splits, shards, sampling quotas, decontamination rules, and domain routing recipes** used to train and evaluate Pantheon (and companion `+Loop` adapters) for each target backbone:

- **[`qwen35-0.8b.md`](qwen35-0.8b.md)** ([`qwen35-0.8b.yaml`](qwen35-0.8b.yaml)) — Complete data recipe for **`Qwen/Qwen3.5-0.8B`** (`Loop SFT`, `Dr.GRPO RLVR`, `Pantheon v2 + Delphi`, dev/calibration slices, reserved `n=400` suite, and 8 official `16K` leaderboards).
- **[`qwen35-9b.md`](qwen35-9b.md)** ([`qwen35-9b.yaml`](qwen35-9b.yaml)) — Complete data recipe for **`Qwen/Qwen3.5-9B`** (verifiable `pool9b` self-distillation & RLVR corpus, `Pantheon v2` 12-domain harvest, and `Pantheon v2.1` decontaminated docstring / bug-fix / concise-math router augmentation).

> **No dataset files are committed to this repository.** Every manifest specifies only the upstream Hugging Face repository IDs, open licenses, exact file/shard selectors, filtering rules, and routing destinations so anyone can reproduce the exact training/evaluation splits independently.

---

## Universal 3-Way Isolation & Decontamination Protocol

Every corpus builder enforces strict **3-way isolation**:

$$\text{Loop SFT / RLVR Train} \;\cap\; \text{Pantheon Harvest Pool} \;\cap\; \text{Eval Benchmarks} \;=\; \varnothing$$

1. **Exact Normalized Hash Deduplication:** Lowercase alphanumeric word normalization + SHA-256 exact match against all indexed evaluation benchmarks AND across internal splits.
2. **13-Word Shingle Matching (`k = 13`):** 64-bit `blake2b` hashes over every sliding 13-word window; any training candidate sharing a single 13-word shingle with any evaluation prompt (or reference answer) is dropped.
3. **Code Entry-Point Collision Guard:** For coding domains (`code_algo`, `code_swe`, `AceCode-87K`, `TACO-verified`), distinctive function names (`len >= 8`, excluding generic names like `solution`, `calculate`, `compute`, `evaluate`, `process_data`) from `HumanEval+` and `MBPP+` are indexed and rejected on match.
4. **Temporal & Integrity Guards:** `TACO-verified` strictly filters `date < 2024-01-01` (pre-`LiveCodeBench v6` release window) and excludes image-dependent problems; `NuminaMath-1.5` strictly excludes `amc_aime`, `metamath`, `synthetic_math`, `cn_k12`, and proof-only items.
5. **Hard Post-Check Assertion:** Every build verifies `surviving_eval_overlaps == 0` and writes a JSON audit summary (`audit.json` / `pool9b.jsonl.audit.json`) recording every kept and dropped count.

---

## Upstream Open-License Summary

All training datasets use permissive open licenses compatible with research and commercial derivative work:

| Upstream Repository | License | Used In |
| :--- | :--- | :--- |
| `allenai/Dolci-Think-SFT-Clean-v2` | ODC-By | `0.8B` & `9B` (`Dodekatheon` 12-domain traces + Pantheon pool) |
| `nvidia/Llama-Nemotron-Post-Training-Dataset` | CC-BY-4.0 | `0.8B` & `9B` (`math`, `stem_science`, `code_swe`, `chat`, `safety`) |
| `HuggingFaceTB/smoltalk2` | Apache-2.0 | `0.8B` & `9B` (`tool_agent`, `tabular_data`, `multilingual`, `general_qa`) |
| `allenai/tulu-3-sft-mixture` | ODC-By | `0.8B` direct no-think retention turns |
| `EleutherAI/hendrycks_math` (train split only) | MIT | `0.8B` Dr.GRPO RLVR (L1–4); `9B` `pool9b` (L2–5) + `v2.1` `apollo` aug |
| `AI-MO/NuminaMath-1.5` | Apache-2.0 | `9B` `pool9b` verifiable math (`olympiads`, `aops_forum`, `cn_contest`, etc.) |
| `openai/gsm8k` (train split only) | MIT | `0.8B` tiny dev sanity slices `[0:8..24]` only (0 train!); `9B` `pool9b` (500) + `v2.1` `apollo` aug |
| `TIGER-Lab/AceCode-87K` | Apache-2.0 | `9B` `pool9b` verifiable Python (`1,200`) + `v2.1` `artemis`/`hephaestus` aug |
| `likaixin/TACO-verified` | Apache-2.0 / MIT | `9B` `pool9b` pre-2024 competitive coding (`937`) |
| `allenai/ai2_arc` (`ARC-Challenge` / `ARC-Easy` train) | CC-BY-SA-4.0 | `9B` `pool9b` science MCQ (`600`) |
