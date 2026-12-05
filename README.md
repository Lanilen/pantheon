# Pantheon

**Pantheon** is a lightweight (~170K–350K active parameters, L3-cache resident) online metacognitive supervision layer for reasoning LLMs.

During `<think>...</think>` generation, Pantheon reads a model's internal hidden states, thought-boundary drift, next-token uncertainty, and (on hybrid linear-attention/GDN models) recurrent state dynamics to provide two capabilities without modifying base model weights:

1. **Pre-Backtrack Detection & Cache Rewind (`Olympus` + `Dodekatheon` MoE)**
   - Detects reasoning detours **before** or **at** lexical onset (`"Wait, no..."`, `"Actually, that's wrong..."`), confirms substantive realizations, truncates the dead-end branch out of the KV cache back to the thought-unit boundary `t0`, and optionally carries the corrective insight across the rewind via norm-preserved recurrent state surgery (`GDNHeadGates`).
2. **Continuous Thinking-Effort Knob (`ConvergenceHead`)**
   - Detects when internal reasoning has converged (strictly before `</think>` is emitted) and cleanly closes `</think>` at a natural line/paragraph boundary — giving binary on/off thinking models a continuous `low` / `medium` / `high` thinking-effort lever.

---

## Architecture

```
Prompt prelude anchor ──► 12-way Router (prompt-level, once per sequence)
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
     2-Stage Backtrack Supervisor                                      ConvergenceHead (171K)
     (strict_pre + onset confirmation)                                 (thinking-effort knob)
                 │                                                                │
                 ▼                                                                ▼
     BoundaryStack rewind + optional                                   Clean </think> closure
     per-head GDN carryover                                            at low / medium / high
```

### Canonical 12-Domain Dodekatheon

| Expert | Domain | Scope |
|---|---|---|
| `apollo` | `math` | Mathematics, algebra, quantitative reasoning |
| `artemis` | `code_algo` | Algorithms, competitive programming, Python logic |
| `hephaestus` | `code_swe` | Software engineering, systems craft |
| `demeter` | `stem_science` | Physics, chemistry, biology, natural sciences |
| `athena` | `logic_verified` | Formal logic, strategic deduction |
| `hestia` | `tabular_data` | Tables, spreadsheets, structured data |
| `hermes` | `tool_agent` | Tool calling, schemas, agentic workflows |
| `zeus` | `precise_if` | Strict instruction following & formatting constraints |
| `dionysus` | `persona_creative` | Persona conditioning & creative writing |
| `aphrodite` | `chat_analysis` | Dialogue, rhetorical analysis, nuance |
| `hera` | `general_qa` | World knowledge & explanations |
| `poseidon` | `multilingual` | Cross-lingual reasoning & translation |

You can use the 12-domain Dodekatheon out of the box or train on any custom set of domains.

---

## Installation

```bash
pip install -e .          # core (torch + safetensors)
pip install -e ".[hf]"    # adds transformers for HFBackend
```

---

## Quickstart (3 Lines)

```python
from pantheon import HFBackend, PantheonKit

# Works on pure-KV transformers (Llama, Qwen3, Gemma, DeepSeek-R1)
# AND hybrid KV+GDN models (Qwen3.5) automatically.
backend = HFBackend.from_pretrained("Qwen/Qwen3.5-0.8B", device="cuda")
kit = PantheonKit.load("/path/to/pantheon_bundle", device="cuda")

res = kit.generate(backend, "Solve: 17 * 24 - 19", effort="medium", max_new=1024)
print(res.final_text)
print(f"rewinds={len(res.rewinds)}, kv={res.final_kv_len}, closed_by_sup={res.closed_by_supervisor}")
```

---

## Plugging in a New Model

Pantheon never couples to a specific LLM implementation. All model interaction goes through `pantheon.ModelBackend`:

### Option A: Any HuggingFace `AutoModelForCausalLM` (Zero Code)

`HFBackend` automatically locates decoder layers, attaches lightweight hooks on `anchor_layer` (~1/3 depth) and `monitor_layer` (~2/3 depth), and detects whether the model has linear-attention/GDN layers (`state_feature_dim = 4 * N_linear`) or is pure-KV (`state_feature_dim = 0`):

```python
from pantheon import HFBackend

backend = HFBackend.from_pretrained(
    "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B",
    anchor_layer=9,    # optional override
    monitor_layer=19,  # optional override
    device="cuda",
)
```

### Option B: Custom Architecture (~40 Lines)

Subclass `pantheon.ModelBackend` and implement `new_session`, `step`, `snapshot`, and `restore` (plus `extract_state_features` only if your architecture has recurrent/SSM state):

```python
from pantheon import BackendSession, ModelBackend, StepTelemetry

class MyModelBackend(ModelBackend):
    @property
    def d_model(self) -> int: ...
    @property
    def device(self) -> str: ...
    @property
    def tokenizer(self): ...
    @property
    def stop_token_id(self) -> int: ...

    def new_session(self, **kwargs) -> BackendSession: ...
    def step(self, session, token_ids, *, is_prefill=False, in_think=True) -> tuple[torch.Tensor, StepTelemetry]: ...
    def snapshot(self, session, store_device="cpu"): ...
    def restore(self, session, snap_t0, *, snap_t2=None, snap_t1=None, carry=None, nav_vec=None) -> dict: ...
```

See [`examples/custom_backend.py`](examples/custom_backend.py) for a complete runnable template, and [`examples/quickstart_looper.py`](examples/quickstart_looper.py) for plugging in an external recurrent-depth `looper` model via `LooperBackend`.

---

## Training or Adapting a Pantheon for a New Model

### 1. Train from Scratch on a New Model

```python
from pantheon import HFBackend
from pantheon.training import harvest_traces, train_pantheon_bundle

backend = HFBackend.from_pretrained("your-org/your-reasoning-model", device="cuda")

# Harvest labeled internal-state traces per domain (strictly disjoint from eval suites!)
domain_traces = {
    "apollo": harvest_traces(backend, math_prompts, max_new=640),
    "artemis": harvest_traces(backend, code_prompts, max_new=640),
    "athena": harvest_traces(backend, logic_prompts, max_new=640),
}

# Trains Olympus + residual specialists + prompt router + ConvergenceHead,
# auto-calibrates (top_k, residual_scale) on val, and verifies safetensors round-trip.
summary = train_pantheon_bundle(domain_traces, out_dir="./my_pantheon_bundle", device="cuda")
```

### 2. Fast ~2–3.5% Recalibration Across Checkpoints

When fine-tuning or quantizing a model that already has a Pantheon bundle, freeze the projection/GRU trunks (~96.5–97.8% of parameters) and recalibrate only norms, heads, and the router in seconds:

```python
from pantheon import PantheonMoE
from pantheon.training import recalibrate_bundle

pan = PantheonMoE.load_bundle("./old_bundle/strict_pre", device="cuda")
stats = recalibrate_bundle(pan, small_domain_traces, target="label_strict_pre", epochs=6, device="cuda")
pan.save_bundle("./adapted_bundle/strict_pre")
```

---

## Repository Layout

```
pantheon/
├── types.py              # StepTelemetry, CarryOverSpec, GenerationConfig, GenerationResult
├── domains.py            # Canonical 12-domain Dodekatheon registry
├── model.py              # Expert (Olympus / Specialist / ConvergenceHead), PantheonMoE, PantheonSupervisor
├── boundaries.py         # Thought-unit BoundaryStack & lexical/contradiction/substantive filters
├── cache.py              # Pure-KV and hybrid KV+GDN snapshot, rewind & recurrent state surgery
├── gdn_gates.py          # Per-head GDN carryover gates (GDNHeadGates)
├── engine.py             # Model-agnostic closed-loop generate() engine & PantheonKit
├── backends/
│   ├── base.py           # Abstract ModelBackend protocol
│   ├── hf.py             # Drop-in HuggingFace AutoModelForCausalLM backend (pure-KV + hybrid GDN)
│   └── looper.py         # Optional recurrent-depth looper backend (lazy import)
└── training/
    ├── harvest.py        # Model-agnostic trace & activation harvester
    ├── train.py          # Unified Olympus + Dodekatheon + Router + ConvergenceHead trainer
    ├── adapt.py          # Fast 2.2% head/norm + router recalibration
    └── metrics.py        # AUROC, recall@5% FPR, event lead time, auto-calibration
```

---

## Running Tests

```bash
python -m unittest discover -s tests -v
```

---

## License

Code in this repository is licensed under the [MIT License](LICENSE). Pretrained supervision bundles released alongside specific base models follow the corresponding model license (e.g. Apache-2.0 for Qwen3.5 derivatives).
