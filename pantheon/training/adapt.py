"""Fast ~2-3.5% head/norm + router portability recalibration for moving an existing Pantheon bundle
onto a newly fine-tuned or quantized checkpoint of the same model family.

Freezes the projection & GRU trunks (~96.5-97.8% of params) and updates only:
  - Input norms (`norm_h`, `norm_dh`, `norm_gdn`, `norm_sc`)
  - Output heads (`head_pull`, `head_depth`)
  - Prompt router (`router_norm`, `router`)
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from pantheon.model import Expert, PantheonMoE
from pantheon.training.metrics import get_state_feat, get_target_labels
from pantheon.training.train import train_prompt_router


def _unfreeze_head_and_norms(exp: Expert) -> list[torch.nn.Parameter]:
    params: list[torch.nn.Parameter] = []
    for name, p in exp.named_parameters():
        is_adapt = name.startswith(("norm_", "head_"))
        p.requires_grad_(is_adapt)
        if is_adapt:
            params.append(p)
    return params


def recalibrate_bundle(
    pan: PantheonMoE,
    domain_traces: dict[str, list[dict]],
    *,
    target: str = "label_strict_pre",
    epochs: int = 6,
    lr: float = 3e-3,
    device: str = "cuda",
) -> dict[str, int]:
    """Recalibrate a pre-trained `PantheonMoE` onto a new checkpoint in seconds (~2.2% params)."""
    pan = pan.to(device)
    for p in pan.parameters():
        p.requires_grad_(False)

    adapt_params: list[torch.nn.Parameter] = []
    if pan.shared_expert is not None:
        adapt_params.extend(_unfreeze_head_and_norms(pan.shared_expert))
    for exp in pan.experts.values():
        adapt_params.extend(_unfreeze_head_and_norms(exp))

    names = [n for n in pan.expert_names if n in domain_traces and domain_traces[n]]
    all_tr = [t for n in names for t in domain_traces[n]]
    if not all_tr:
        raise ValueError(
            f"No matching non-empty traces found in `domain_traces` for experts {pan.expert_names}."
        )

    # 1. Re-fit the prompt router first so routing matches the new checkpoint's prelude space.
    train_prompt_router(
        pan,
        [(pan.expert_names.index(n), domain_traces[n]) for n in names],
        device=device,
    )
    # Re-unfreeze head/norm params (train_prompt_router freezes experts).
    adapt_params = []
    if pan.shared_expert is not None:
        adapt_params.extend(_unfreeze_head_and_norms(pan.shared_expert))
    for exp in pan.experts.values():
        adapt_params.extend(_unfreeze_head_and_norms(exp))

    n_pos = sum(float(get_target_labels(t, target).sum().item()) for t in all_tr)
    n_tot = sum(len(get_target_labels(t, target)) for t in all_tr)
    pos_w = torch.tensor([min(30.0, (n_tot - n_pos) / max(1.0, n_pos))], device=device)
    opt = torch.optim.AdamW(adapt_params, lr=lr, weight_decay=1e-2)

    for _ in range(epochs):
        pan.train()
        for idx in torch.randperm(len(all_tr)).tolist():
            tr = all_tr[idx]
            h_t = tr["h_t"].to(device).unsqueeze(0)
            h_t0 = tr["h_t0"].to(device).unsqueeze(0)
            st = get_state_feat(tr, device)
            sc = tr["scalar_feat"].to(device).unsqueeze(0)
            anchor = tr["prompt_anchor"].to(device).unsqueeze(0)
            y = get_target_labels(tr, target).to(device).unsqueeze(0)

            opt.zero_grad(set_to_none=True)
            pl, _, _, _ = pan(h_t, h_t0, st, sc, prompt_anchor=anchor)
            loss = F.binary_cross_entropy_with_logits(pl, y, pos_weight=pos_w)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(adapt_params, 1.0)
            opt.step()

    pan.eval()
    n_adapt = sum(p.numel() for p in adapt_params) + pan.router_norm.numel() + sum(p.numel() for p in pan.router.parameters())
    return {"adapted_params": n_adapt, "total_params": pan.n_params()}
