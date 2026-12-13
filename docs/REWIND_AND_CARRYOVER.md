# Rewind Engine, Structural Boundaries & Recurrent Carryover

## Overview

This document explains how Pantheon detects dead-end branches, selects safe rewind targets (including code-aware block splicing), transplants recurrent GDN state across a KV rewind, and applies rewind-triggered temperature escalation.

## Plain-English Intuition

When a reasoning model realizes it took a wrong turn inside `<think>`, standard autoregressive decoding can only append more text — leaving the entire failed detour sitting in the KV cache where it continues to distract later attention heads.

Pantheon turns that append-only trace into a clean four-step edit:
1. **Spot the dead end early, then wait briefly:** When the monitor predicts an imminent backtrack, it waits a few dozen tokens for the model to finish spelling out *why* the path failed (the **crystallization window**).
2. **Pick a safe landing point:** Pantheon tracks natural paragraph breaks and complete code blocks so it never rewinds into the middle of an indented loop or half-finished function.
3. **Erase the detour from KV, carry the lesson in memory:** Attention KV tokens from the dead end are truncated cleanly back to the checkpoint `t0`, while on hybrid GDN models a tiny, norm-preserved blend of the realization state is transplanted into the recurrent memory (`GDNHeadGates`) so the model remembers *not* to repeat the mistake.
4. **Nudge stuck loops gently:** Single rewinds stay strictly greedy (`t = 0`), while repeated back-to-back rewinds (`rw >= 2`) briefly raise temperature to help the model escape a deterministic attractor before cooling back down.

> **Conceptual lens (and an honest caveat):** Append-only `<think>` generation is structurally *monotonic* at the KV-cache level — retracted hypotheses stay in self-attention and keep pulling small models back into loops. Pantheon's KV truncation + GDN carryover can be viewed as a **very lightweight, post-hoc neural approximation of non-monotonic belief revision** (contracting a falsified branch from KV while retaining the negative lesson in recurrent state). This is not rigorous: on an unstructured thinking backbone like `Qwen3.5`, boundary detection and state blending remain heuristic approximations. A genuinely rigorous version requires training a future backbone natively for *structured thinking* with explicit branch and revision markers so rewind boundaries and recurrent blending are exact rather than inferred.

The exact state machine, code-aware boundary rules, GDN surgery equations, and thermal schedule follow below.

---

## 1. Two-Stage Backtrack Detection & Crystallization Window

![Two-Stage Crystallization, KV Excision & GDN Carryover](assets/rewind_crystallization_timeline.png)

Single-token lexical triggers (`"Wait"`) fire far too often on benign self-checks, while purely neural triggers without confirmation risk interrupting productive reasoning. Pantheon uses a **2-stage state machine** (`pantheon/engine.py` and `llama-pantheon.cpp`):

```text
  t0 (checkpoint)         t1 (pre_armed)             t2 (commit rewind)
──┼───────────────────────┼──────────────────────────┼──────────────────►
  │   dead-end branch     │  crystallization window  │
  │  (to be pruned from   │  (12–56 tokens: model    │  1. Truncate KV back to t0
  │   attention KV cache) │   articulates the error) │  2. Carry GDN state S(t2) -> t0
  └───────────────────────┴──────────────────────────┘  3. Resume fresh decode from t0
```

1. **Stage 1 (`strict_pre` arming at `t1`):**
   - `strict_pre` MoE fires above threshold (after `min_rewind_tokens` since `t0` and outside cooldown).
   - Pantheon snapshots the model state at `t1` and opens a **crystallization window** (`min_crystal_tokens = 12`, `max_crystal_tokens = 56`) rather than rewinding immediately.
   - Letting the model finish spelling out *why* the branch failed populates the GDN recurrent state with the corrective realization before the detour is erased from KV.
2. **Stage 2 (`onset` confirmation + lexical & substantive filters at `t2`):**
   - Inside `[t1, t2]`, a rewind commits only when:
     - `onset` MoE confirms above threshold (or lexical backtrack/contradiction pattern matches),
     - the realization passes the **substantive filter** (`is_substantive_realization`: rejects empty filler like `"Wait, let me check"`), and
     - the pruned branch fingerprint has not already been pruned from this exact checkpoint (prevents ping-ponging into the identical detour).
3. **Target Selection (`head_depth`):**
   - `BoundaryStack` selects checkpoint `t0` using `strict_pre`'s predicted `depth_back ∈ {0, 1, 2}` (clamped by `domain_max_depth`), skipping any checkpoint whose `rewinds_from_here >= max_rewinds_per_unit`.

---

## 2. Structural `BoundaryStack` & `CodeBlockTracker`

### Why Flat `\n` Checkpoints Break on Code

Trace analysis of `Qwen3.5-0.8B` coding generations revealed three structural failure modes when using flat newline checkpoints:
1. **`98.4%` of closed code `<think>` traces emit unfenced inline Python** (`def foo(...):\n    ...`), causing **`18.5%`** of flat `\n` checkpoints to land **mid-function** — rewinding into the middle of an indented loop or half-written `if` body destroys syntax.
2. **Benign forward-design idioms trigger lexical false positives:** Qwen frequently writes `"Wait, but how should we handle empty lists?"` or `"Wait, what if n == 0?"` while designing new features — not backtracking.
3. **Recurrent carry-over at `α = 0.85` causes code echo loops:** Carrying `85%` of the old code's GDN state across a rewind caused the model to re-emit the same buggy function signature `4×` in a row.

### Code-Aware Fix (`pantheon/boundaries.py` & `llama-pantheon.cpp`)

`CodeBlockTracker` tracks both fenced (`` ``` ``) and unfenced indented or braced code blocks at the line level, detecting `def`, `class`, `fn`, `struct`, `int`, `import`, `for`, `while`, brace depth (ignoring string literals), and prose-start transitions:

- **Typed Checkpoints:** Every checkpoint pushed to `BoundaryStack` is tagged (`CP_PROSE_PARA`, `CP_CODE_ENTRY`, `CP_CODE_EXIT`, `CP_TOP_DECL`).
- **Zero Mid-Code Landings:** While `tracker.in_code` is true, interior newlines are suppressed (`mid_code_suppressed` telemetry). Checkpoints only land at atomic block boundaries (`code_entry` or `code_exit`).
- **Strict Code Guard (`--code-strict-guard`):** Filters benign forward-design questions (`"Wait, but how/what/should..."`) from firing code rewinds and protects `cp0` (the prompt boundary) from `depth=2` full wipes.
- **Deferred Code-Block Splice (`--code-splice-only`):** Scoped strictly to code domains (`artemis`, `hephaestus` where default `eff_max_rewinds == 0`):
  - **No rewinds fire before a complete code block has been drafted.**
  - If a contradiction fires *after* a code block has exited, Pantheon lets the model finish drafting its replacement block, then cleanly splices out the obsolete first block (with `--code-rewind-alpha 1.0`, full GDN state transfer from `t2` without `0.85` echo bleed, capped at `--code-max-rewinds 4`).
- **Important invariant (`CP_PROSE_PARA`):** Only `CP_CODE_EXIT` bypasses `min_unit_tokens`; bypassing `min_unit_tokens` on prose paragraphs artificially shortened `head_depth` rewind spans and hurt closure (caught in `code_dev48` ablation; see [EXPERIMENT_LOGLINE.md](EXPERIMENT_LOGLINE.md)).

---

## 3. KV Truncation & Norm-Preserved GDN Carryover (`pantheon/cache.py`)

When committing a rewind from `t2` back to `t0`:

1. **Attention KV Cache:** Hard-truncated to `abs_seq_len(t0)`. All polluting tokens in `(t0, t2]` vanish completely from future self-attention keys and values — **zero KV bloat** and **zero attention pollution**.
2. **Short Causal Convolution State (`conv_state`):** Hard-restored to `t0` (`conv_mode = "hard"`) so local 4-token n-gram syntax remains 100% consistent with the prefix at `t0`.
3. **Recurrent GDN State (`recurrent_state`):** For each recurrent layer $`\ell`$ and head $`h`$, Pantheon computes a **norm-preserved blend** between the pre-detour state $`S_{t_0}`$ and the post-realization state $`S_{t_2}`$:

   ```math
   \tilde{S}_{\ell, h} = (1 - \alpha_{\ell, h})\, S^{(t_0)}_{\ell, h} + \alpha_{\ell, h}\, S^{(t_2)}_{\ell, h}, \qquad S^{\text{new}}_{\ell, h} = \tilde{S}_{\ell, h} \cdot \frac{\|S^{(t_0)}_{\ell, h}\|_F}{\|\tilde{S}_{\ell, h}\|_F + \epsilon}
   ```

- On **pure-KV transformers** (`gdn_dim == 0`), Pantheon gracefully performs a clean KV truncation (`kind = "hard"`).
- On **hybrid KV+GDN models** (`Qwen3.5`), the GDN fast-weight memory carries the *negative lesson* ("don't repeat that dead end") across the rewind without keeping a single token of the dead end in the KV cache — preventing both the **amnesia** of naive truncation and the **context poisoning** of append-only thinking.

---

## 4. Dynamic Rewind-Triggered Temperature Escalation

![Rewind x Temperature Crossover and Code Routing Diagnostic](assets/rewind_thermal_crossover.png)

Controlled `n=400` temperature sweeps revealed a sharp **Rewind × Temperature Crossover**:
- On clean traces (`rw = 0` or `rw = 1`), any static heating (`t = 0.4` / `0.6`) **degrades exact arithmetic & state tracking by `-12 to -18 pp`**.
- On stuck multi-rewind chains (`rw >= 2..3`), greedy decoding (`t = 0.0`) stays trapped in the same deterministic attractor, whereas mild heating (`t = 0.4`) **boosts solve rate by `+17 pp` (`apollo`) to `+57 pp` (`athena`)**.

### Production Schedule (`Col 4 v2`: `step2 + 1.5× cooloff`)

```bash
--rw-temp-mode step \
--rw-temp-val 0.4 \
--rw-temp-step-offset 1 \
--rw-temp-cooloff-mult 1.5 \
--rw-temp-cool-after-think
```

- **`rw = 0` and `rw = 1`:** Strictly greedy **`t = 0.0`** — 100% bit-exact untouched on clean and single-rewind traces.
- **`rw = 2`:** Escalates to `t = 0.1`.
- **`rw = 3`:** Escalates to `t = 0.2`.
- **`rw >= 4`:** Caps at `t = 0.4`.
- **Automatic Cooloff (`1.5 × max_rw_len`):** After `1.5×` the length of the longest rewind in new emitted tokens without another stall, temperature snaps cleanly back to greedy **`t = 0.0`**.
- **Post-`<think>` Cooloff (`--rw-temp-cool-after-think`):** The final answer after `</think>` is always decoded at crisp greedy **`t = 0.0`**.

Across the reserved `n=400` validation suite, this schedule averaged only **`134.4` heated tokens/item (`<2%` of tokens)**, kept `rw = 0..1` completely intact (`0` net loss on `rw = 1`), and lifted **`rw >= 2` (`n = 86`) by `+5.8 pp` (`41.9% → 47.7%`, `+10 wins / -5 losses`)**.

---

## 5. Delphi Convergence Oracle (`effort = low | medium | high`)

`Delphi` runs strictly inside `<think>` once `generated_tokens >= domain_min_think`:
- When $P_{\text{Delphi}}(t) \ge \tau_{\text{effort}}$ for `3` consecutive tokens, Pantheon arms a clean closure and injects `</think>\n\n` at the next line/paragraph boundary.
- Default `effort` presets (`pantheon/engine.py`): `low` (aggressive compression), `medium` (balanced production default), `high` (conservative closure).
- **Important finding on `Delphi` semantics:** Diagnostic logging of `close_delphi_prob` proved that Delphi detects *syntactic/structural wrap-up readiness* — **not** factual correctness — saturating at `0.94–0.99` on `100%` of natural `</think>` closures, right or wrong. On `Col 4` (`+Loop`), Delphi closures outperformed Loop-only `85/158` vs `77/158` (`+8` items) while slashing KV **`-81%`** (`865` vs `4,592` tok) on the exact same `158` items.
