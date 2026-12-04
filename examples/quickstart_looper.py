"""Quickstart: plug an optional external `looper` recurrent-depth model into Pantheon."""
from __future__ import annotations

import argparse

from pantheon import LooperBackend, PantheonKit


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Pantheon with an optional `looper` backend.")
    ap.add_argument("--model", required=True, help="Base HF model path")
    ap.add_argument("--adapter", required=True, help="Looper adapter .safetensors path")
    ap.add_argument("--bundle", required=True, help="Pantheon bundle root directory")
    ap.add_argument("--gdn-gates", default=None, help="Optional GDNHeadGates .safetensors")
    ap.add_argument("--effort", default="medium", choices=("off", "low", "medium", "high"))
    ap.add_argument("--T", type=int, default=4)
    ap.add_argument("--halt-thr", type=float, default=0.92)
    ap.add_argument("--prompt", default="Solve for x: 3x + 7 = 28")
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    # External `looper` import stays strictly in user code — never a core Pantheon dependency.
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from looper.model import LoopedQwen35

    tok = AutoTokenizer.from_pretrained(a.model)
    base = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).to(a.device)
    lm = LoopedQwen35.from_pretrained(base, a.adapter).to(a.device).eval()

    backend = LooperBackend(lm, tok, T=a.T, halt_thr=a.halt_thr, device=a.device)
    kit = PantheonKit.load(a.bundle, gdn_gates_path=a.gdn_gates, device=a.device)

    res = kit.generate(backend, a.prompt, effort=a.effort, max_new=a.max_new)
    print(res.final_text)
    print(
        f"\n[pantheon+looper] finish={res.finish} kv={res.final_kv_len} "
        f"mean_T={res.mean_T} skip={res.t1_skip_rate:.2%} rewinds={len(res.rewinds)}"
    )


if __name__ == "__main__":
    main()
