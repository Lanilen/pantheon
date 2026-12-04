"""Quickstart: run Pantheon supervision on any HuggingFace CausalLM (pure-KV or hybrid GDN)."""
from __future__ import annotations

import argparse

from pantheon import HFBackend, PantheonKit


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Pantheon on any HuggingFace reasoning model.")
    ap.add_argument("--model", required=True, help="HF repo ID or local path (e.g. Qwen/Qwen3.5-0.8B)")
    ap.add_argument("--bundle", required=True, help="Path to saved Pantheon bundle directory")
    ap.add_argument("--gdn-gates", default=None, help="Optional path to learned GDNHeadGates .safetensors")
    ap.add_argument("--effort", default="medium", choices=("off", "low", "medium", "high"))
    ap.add_argument("--prompt", default="A store sells apples for $2 and pears for $3. If Sam buys 4 apples and 5 pears, how much does he spend?")
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    backend = HFBackend.from_pretrained(a.model, device=a.device)
    kit = PantheonKit.load(a.bundle, gdn_gates_path=a.gdn_gates, device=a.device)

    res = kit.generate(backend, a.prompt, effort=a.effort, max_new=a.max_new)
    print(res.final_text)
    print(
        f"\n[pantheon] finish={res.finish} kv={res.final_kv_len} fwd={res.total_forward_steps} "
        f"rewinds={len(res.rewinds)} closed_by_sup={res.closed_by_supervisor}"
    )


if __name__ == "__main__":
    main()
