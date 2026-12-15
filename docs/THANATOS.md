# Thanatos: Tail Doomloop Catcher & Calibration Guide

## Overview

**Thanatos** is Pantheon's inference-time tail doomloop catcher. It adds **zero model weights and requires zero training**: it watches the raw generated token stream for repetitive collapse, cuts the loop back to where it started, injects an escalating steering nudge with a short high-temperature burst to knock the model out of greedy attractors, and cleanly closes `</think>` on the final strike.

Thanatos is built directly into the [Polaris `llama.cpp` fork (`polaris` / `thanatos`)](https://github.com/Lanilen/llama.cpp), baked into Pantheon GGUF v3 sidecars via `pantheon.thanatos.phrases`, and mirrored 1:1 in [`pantheon/thanatos.py`](../pantheon/thanatos.py) for offline threshold calibration on any new backbone.

> **When to add Thanatos:** Always add and calibrate Thanatos **last** — *after* the backbone, optional recurrent loop, Pantheon monitors, GDN carryover gates, and Delphi are trained and validated. Turning on a loop catcher early can hide real routing, carryover, or training bugs that are better fixed structurally first.

---

## How It Works

Even well-trained reasoning models with Pantheon + Delphi can occasionally fall into an infinite tail loop — repeating the same paragraph, cycling between two candidate derivations, or emitting endless boilerplate code after `</think>` until they slam into `max_tokens`.

Pantheon's learned monitors (`Olympus` / `Dodekatheon`) catch *semantic* dead ends when the model is about to backtrack (`"Wait, that's wrong..."`), and `Delphi` closes thinking once reasoning converges. Neither catches a model that stops realizing it is stuck and simply repeats itself forever.

Thanatos fills that exact gap in four simple steps:

1. **Watch the tail for collapse.** Every 4 tokens inside `<think>`, Thanatos runs a fast (`< 5 µs`) pure token-ID check over the recent tail for exact periodic cycles, heavily repeated `k`-token phrases, or collapsing vocabulary diversity.
2. **Rewind cleanly without stacking banners.** When a loop triggers, Thanatos truncates the generated tokens and KV cache back to the *first* occurrence of the loop — and if the model loops again within 512 tokens of a previous escape, it rewinds all the way back *before* the previous Thanatos banner so failed nudges never pile up in context.
3. **Nudge, heat, and hold `<think>` open briefly.** Thanatos injects one of three escalating reasoning-focused phrases (stored right inside the Pantheon GGUF sidecar), raises sampling temperature briefly (`0.8` for `100` tokens) to escape deterministic attractors, and suppresses `</think>` + Delphi for `48` tokens so smaller models actually re-derive instead of bailing out on the very next token.
4. **Hard exit + answer-side kill-switch.** After `3` failed escapes, the 4th strike cleanly closes `</think>` so the model writes a final answer instead of burning to `max_tokens`. Outside `<think>`, the same detector acts as a kill-switch on final-answer loops, truncating the repeating tail and stopping immediately.

---

## Technical Details

### 1. Three-Stage Tail Detector (`detect_tail_doomloop`)

Implemented identically in C++ (`llama_pantheon::detect_tail_doomloop`) and Python ([`pantheon/thanatos.py`](../pantheon/thanatos.py)). Given generated token IDs `gen_ids[0..n)` and a minimum floor index `floor_idx`:

1. **Exact periodic tail cycle (`reason="periodic"`):** Scans candidate periods

```math
p \in \left[4,\ \min\!\left(512,\ \lfloor \text{avail}/3 \rfloor\right)\right]
```

   from the tail backwards. Triggers if at least `3` contiguous exact copies exist and `copies * p >= max(min_span, 2 * k)`.
2. **Trailing-window `k`-mer repeat (`reason="kmer_repeat"`):** Hashes all `k`-mers inside the trailing `window` tokens (`default: k=16, window=4096`). Triggers if any exact `k`-mer occurs `>= min_kmer_repeats` times (`default: 12`), spans `>= max(min_span, 2 * k)` tokens, and its latest occurrence ends within `tail_proximity = clamp(window // 4, 128, 512)` tokens of the tail.
3. **Trailing unique `k`-mer saturation (`reason="kmer_saturation"`):** Checks trailing `256`-token and `512`-token windows for drifting or mutating loops where no single exact `k`-mer crosses `min_kmer_repeats`, computing:

```math
u = \frac{|\text{unique } k\text{-mers in tail window}|}{\text{total } k\text{-mers in tail window}}
```

   Triggers when `u < sat_ratio` (`default: 0.30`).

### 2. Calibrated Defaults & Escape Parameters

| Parameter | Default (`v3`) | `llama-pantheon-eval` CLI Flag | Purpose |
| :--- | :---: | :--- | :--- |
| `kmer_len` | `16` | `--thanatos-kmer-len` | Token length of repeated n-gram |
| `window` | `4096` | `--thanatos-window` | Trailing lookback window for repeat counts |
| `min_kmer_repeats` | `12` | `--thanatos-repeats` | Repeat threshold before triggering `kmer_repeat` |
| `min_span` | `48` | `--thanatos-min-span` | Minimum span in tokens between first and last repeat |
| `sat_ratio` | `0.30` | `--thanatos-sat-ratio` | Trailing `256`/`512`-tok unique-k-mer saturation floor |
| `max_escapes` | `3` | `--thanatos-max-escapes` | Escapes before 4th strike closes `</think>` |
| `escape_temp` | `0.8` | `--thanatos-temp` | High-temperature burst to escape greedy attractors |
| `escape_temp_tokens` | `100` | `--thanatos-temp-tokens` | Duration of high-temperature burst |
| `min_think_after_escape` | `48` | `--thanatos-min-think-after-escape` | Masks `</think>` logit to `-1e30` and pauses Delphi after escape |
| `rollback_step` | `0` | `--thanatos-rollback-step` | Optional extra checkpoints to step back per strike |

**Critical runtime invariants:**
- **Budget isolation:** `n_doom_escapes` is kept strictly separate from Pantheon's `n_rewinds` counter so Thanatos escapes never leak into `--rw-temp-mode step` ladders or Pantheon rewind limits.
- **Checkpoint protection:** The pre-escape checkpoint (`last_doom_pre_gen_idx`) is pinned against boundary-stack eviction so consecutive strikes can roll back cleanly without stacking multiple escape banners.
- **Answer-side kill-switch (`!in_think`):** Runs `detect_tail_doomloop` on tokens emitted after `</think>`, truncates the repeating tail, sets `stopped_by_thanatos_answer=true`, and terminates cleanly.

### 3. Default Baked Phrases & Bidirectional GGUF Compatibility

`pantheon/export_gguf.py` embeds the escalating phrase bank as a GGUF v3 string array under `pantheon.thanatos.phrases`:

1. `"\nWait — I'm going in circles. Let me drop this line of thought and approach the problem from a fresh angle:\n"`
2. `"\nHold on, that angle looped too. Let me discard that attempt, re-read the problem carefully, and try a different method:\n"`
3. `"\nLet me step back one last time, keep only what I have actually verified, and carefully finish the derivation:\n"`

Compatibility is bidirectional:
- Older pre-Thanatos `llama.cpp` binaries safely ignore the extra `pantheon.thanatos.phrases` GGUF metadata key.
- Newer Thanatos-enabled binaries automatically fall back to the identical C++ built-in phrase bank (`llama_pantheon::default_thanatos_phrases()`) when loading older GGUF sidecars that predate Thanatos.

---

## How to Add & Calibrate Thanatos on a New Model

Because different tokenizers have different fertility (tokens per word/symbol), **never copy thresholds blindly onto a new model family**. Follow this four-step workflow once your baseline (non-Thanatos) benchmarks are complete:

### Step 1: Collect Baseline Traces Without Thanatos

Run your full baseline evaluation without `--thanatos` and save the raw JSONL outputs (`id`, `text`). Separate traces into:
- **Unclosed traces** (`"</think>" not in text`): cap-hitting candidates where Thanatos should fire.
- **Closed traces** (`"</think>" in text`): clean reasoning traces where false triggers should stay minimal.

### Step 2: Sweep `(k, w, r, sat_ratio)` Offline

Run the built-in calibration sweep on your baseline JSONLs using the target model's exact tokenizer:

```bash
python -m pantheon.thanatos calibrate \
  --traces baseline_math.jsonl baseline_code.jsonl baseline_reasoning.jsonl \
  --tokenizer /path/to/your-base-model \
  --max-closed-pct 3.0
```

*(For very large corpora of 10,000+ traces, the companion C++ scanner `thanatos_scan` in [Looper](https://github.com/Lanilen/looper) runs the identical `llama_pantheon::detect_tail_doomloop` function over `libllama.so` in `vocab_only=true` mode in a few seconds.)*

**What to look for in the sweep:**
- **Target:** Maximize unclosed-trace capture (typically `>= 80%` on structured domains) while keeping closed-trace triggers `<= 2–3%`.
- **Inspect the tripped closed traces!** On `Qwen3.5-9B`, naive thresholds (`k=12, w=2048, r=4, s=0.45`) falsely fired on `49.5%` of closed traces (`9,570` items), whereas calibrated `k=16, w=4096, r=12, s=0.30` cut closed triggers **19×** down to `2.63%` (`0.19%` on `0.8B`) — and inspecting those remaining closed hits showed a median length of `9,267` tokens of genuine multi-thousand-token second-guessing loops rather than healthy short traces.

### Step 3: Pilot on 20–30 Unclosed Torture Cases

Before running a full benchmark audit, pull ~24 unclosed cap-hitting traces across math and code and run them live with `--thanatos`:
- Check that smaller models do not immediately emit `</think>` on token #1 after an escape (tune `--thanatos-min-think-after-escape`, default `48`).
- Check that post-`</think>` code/prose answers do not loop (verify the answer-side kill-switch catches them cleanly).
- Check whether `escape_temp` (`0.8`) is high enough to break greedy cycles without causing gibberish.

### Step 4: Bake Phrases into the GGUF Sidecar & Run with CLI Overrides

Bake the default (or model-tailored) phrases into your Pantheon GGUF v3 sidecar at export time:

```bash
# Bake default 3-stage escalating phrases:
python -m pantheon.export_gguf \
  --bundle ./pantheon_bundle \
  --out ./model-pantheon-thanatos.gguf \
  --anchor-layer 7 --monitor-layer 15 --base-name YourModel

# Or bake custom phrases (repeatable):
python -m pantheon.export_gguf \
  --bundle ./pantheon_bundle \
  --out ./model-pantheon-thanatos.gguf \
  --thanatos-phrase $'\nWait — I am looping. Trying a fresh method:\n' \
  --thanatos-phrase $'\nStill stuck. Re-reading the constraints carefully:\n' \
  --thanatos-phrase $'\nFinal attempt — keeping only verified steps:\n'
```

At inference time in `llama-pantheon-eval`, enable Thanatos with `--thanatos` (it automatically loads `pantheon.thanatos.phrases` from the GGUF, or you can override the full bank or individual slots from the CLI):

```bash
llama-pantheon-eval \
  -m YourModel-BF16.gguf -ngl 99 -c 32768 -fa on -ctk f16 -ctv f16 \
  --pantheon model-pantheon-thanatos.gguf --pantheon-effort medium \
  --thanatos \
  --thanatos-kmer-len 16 --thanatos-window 4096 --thanatos-repeats 12 --thanatos-sat-ratio 0.30 \
  --thanatos-max-escapes 3 --thanatos-temp 0.8 --thanatos-temp-tokens 100 \
  --thanatos-min-think-after-escape 48 \
  --prompts prompts.jsonl --out results.jsonl
```

Optional CLI phrase overrides (highest precedence first):
- `--thanatos-phrase-1 "..."`, `--thanatos-phrase-2 "..."`, `--thanatos-phrase-3 "..."` — override individual slots while keeping the remaining GGUF-baked phrases.
- `--thanatos-phrase "..."` (repeatable) — replace the entire phrase bank for that run.

### Step 5: Exact Unbiased Delta Auditing

Because Thanatos is a **bit-exact no-op** on any trace where `detect_tail_doomloop` never fires, you can measure an exact, selection-bias-free delta across an entire multi-benchmark corpus by auditing your baseline JSONLs and rerunning *only* the triggered items:

```bash
python -m pantheon.thanatos audit \
  --traces baseline_all.jsonl \
  --tokenizer /path/to/your-base-model \
  --kmer-len 16 --window 4096 --repeats 12 --sat-ratio 0.30 \
  --out-hits thanatos_hits.jsonl
```

Merge the rerun outputs for `thanatos_hits.jsonl` over the baseline JSONLs and re-grade with the exact official graders to get both accuracy deltas (`+rescued / -regressed`) and token savings.
