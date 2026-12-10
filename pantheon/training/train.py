"""Unified trainer for Olympus (shared stem) + N-Expert PantheonMoE + Cross-Domain Delphi Oracle.

Works identically on traces harvested from ANY model (`gdn_dim == 0` pure-KV or hybrid KV+GDN).
Automatically calibrates `(top_k, residual_scale)` on held-out validation traces and verifies
safetensors round-trip fidelity before writing `pantheon_summary.json`.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn.functional as F

from pantheon.model import Expert, ExpertConfig, PantheonMoE
from pantheon.training.metrics import (
    _event_indices,
    auroc,
    calibrate_pantheon,
    eval_expert,
    eval_pantheon,
    get_state_feat,
    get_target_labels,
    split_traces,
)


def _infer_dims(traces: list[dict]) -> tuple[int, int]:
    d_model = int(traces[0]["h_t"].shape[-1])
    sf = traces[0].get("state_feat")
    if sf is None:
        sf = traces[0].get("gdn_feat")
    gdn_dim = int(sf.shape[-1]) if (sf is not None and sf.ndim >= 2) else 0
    return d_model, gdn_dim


def _has_depth_labels(traces: list[dict]) -> bool:
    for tr in traces:
        yd = tr.get("label_depth")
        if yd is not None and bool((yd >= 0).any().item()):
            return True
    return False


def compute_domain_think_quantiles(domain_traces: dict[str, list[dict]]) -> dict[str, dict]:
    """Compute empirical `</think>` closure-length quantiles per domain from harvested traces."""
    out: dict[str, dict] = {}
    for name, trs in domain_traces.items():
        closed = sorted(
            int(tr["think_close_idx"])
            for tr in trs
            if tr.get("think_close_idx") is not None and int(tr["think_close_idx"]) >= 12
        )
        entry: dict = {"n_closed": len(closed), "n_total": len(trs)}
        if closed:
            def _q(q: float) -> int:
                pos = q * (len(closed) - 1)
                lo = int(pos)
                hi = min(len(closed) - 1, lo + 1)
                val = closed[lo] + (pos - lo) * (closed[hi] - closed[lo])
                return int(round(val))
            entry.update({
                "p10": _q(0.10),
                "p25": _q(0.25),
                "p50": _q(0.50),
                "p75": _q(0.75),
                "p90": _q(0.90),
            })
        out[name] = entry
    return out


def _depth_class_weights(traces: list[dict], n_classes: int = 3, *, max_weight: float = 8.0, device: str = "cuda") -> torch.Tensor | None:
    """Compute smoothed inverse-frequency class weights for imbalanced rewind depth `{0, 1, 2}`."""
    counts = torch.zeros(n_classes, dtype=torch.float64)
    for tr in traces:
        yd = tr.get("label_depth")
        if yd is None:
            continue
        for c in range(n_classes):
            counts[c] += float((yd == c).sum().item())
    total = float(counts.sum().item())
    if total <= 0:
        return None
    present = counts > 0
    if int(present.sum().item()) <= 1:
        return None
    w = torch.ones(n_classes, dtype=torch.float64)
    n_pres = float(present.sum().item())
    for c in range(n_classes):
        if counts[c] > 0:
            w[c] = min(max_weight, (total / (n_pres * counts[c])) ** 0.75)
    w = w / w[present].mean().clamp_min(1e-6)
    return w.to(device=device, dtype=torch.float32)


def train_olympus(
    train_traces: list[dict],
    val_traces: list[dict],
    *,
    target: str,
    epochs: int = 16,
    lr: float = 1e-3,
    bottleneck: int = 64,
    hidden: int = 96,
    use_gru: bool = True,
    depth_loss_weight: float = 0.25,
    balance_depth_classes: bool = True,
    seed: int = 0,
    device: str = "cuda",
) -> tuple[Expert, dict]:
    """Train the always-on shared generalist stem (`Olympus`)."""
    torch.manual_seed(seed)
    d_model, gdn_dim = _infer_dims(train_traces)
    cfg = ExpertConfig(
        d_model=d_model,
        gdn_dim=gdn_dim,
        bottleneck=bottleneck,
        hidden=hidden,
        use_gru=use_gru,
    )
    model = Expert(cfg).to(device)
    use_depth = (target == "label_strict_pre") and depth_loss_weight > 0.0 and _has_depth_labels(train_traces)
    depth_w = (
        _depth_class_weights(train_traces, cfg.max_depth_classes, device=device)
        if (use_depth and balance_depth_classes)
        else None
    )

    n_pos = sum(float(get_target_labels(t, target).sum().item()) for t in train_traces)
    n_tot = sum(len(get_target_labels(t, target)) for t in train_traces)
    pos_weight = torch.tensor([min(30.0, (n_tot - n_pos) / max(1.0, n_pos))], device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)

    best_auc = -1.0
    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_metrics: dict = {}

    for ep in range(1, epochs + 1):
        model.train()
        for idx in torch.randperm(len(train_traces)).tolist():
            tr = train_traces[idx]
            h_t = tr["h_t"].to(device).unsqueeze(0)
            h_t0 = tr["h_t0"].to(device).unsqueeze(0)
            st = get_state_feat(tr, device)
            sc = tr["scalar_feat"].to(device).unsqueeze(0)
            y = get_target_labels(tr, target).to(device).unsqueeze(0)

            opt.zero_grad(set_to_none=True)
            pl, dl, _ = model(h_t, h_t0, st, sc)
            loss = F.binary_cross_entropy_with_logits(pl, y, pos_weight=pos_weight)
            if use_depth and "label_depth" in tr:
                yd = tr["label_depth"].to(device)
                if bool((yd >= 0).any().item()):
                    loss = loss + depth_loss_weight * F.cross_entropy(
                        dl[0], yd, weight=depth_w, ignore_index=-100
                    )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        m = eval_expert(model, val_traces, target, device=device)
        if m["auroc"] == m["auroc"] and m["auroc"] > best_auc:
            best_auc = m["auroc"]
            best_metrics = {"epoch": ep, **m}
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
    model.eval()
    return model, best_metrics


def train_residual_specialist(
    olympus: Expert,
    train_traces: list[dict],
    val_traces: list[dict],
    *,
    target: str,
    residual_scale: float = 0.5,
    epochs: int = 12,
    lr: float = 1e-3,
    bottleneck: int = 32,
    hidden: int = 48,
    depth_loss_weight: float = 0.25,
    balance_depth_classes: bool = True,
    device: str = "cuda",
) -> Expert:
    """Train a tiny zero-init domain residual specialist on top of frozen `Olympus`."""
    torch.manual_seed(0)
    cfg = ExpertConfig(
        d_model=olympus.cfg.d_model,
        gdn_dim=olympus.cfg.gdn_dim,
        bottleneck=bottleneck,
        hidden=hidden,
        use_gru=olympus.cfg.use_gru,
    )
    res = Expert(cfg).to(device)
    torch.nn.init.zeros_(res.head_pull.weight)
    torch.nn.init.zeros_(res.head_pull.bias)
    torch.nn.init.zeros_(res.head_depth.weight)
    torch.nn.init.zeros_(res.head_depth.bias)
    use_depth = (target == "label_strict_pre") and depth_loss_weight > 0.0 and _has_depth_labels(train_traces)
    depth_w = (
        _depth_class_weights(train_traces, cfg.max_depth_classes, device=device)
        if (use_depth and balance_depth_classes)
        else None
    )

    olympus.eval()
    n_pos = sum(float(get_target_labels(t, target).sum().item()) for t in train_traces)
    n_tot = sum(len(get_target_labels(t, target)) for t in train_traces)
    if n_pos < 1.0:
        res.eval()
        return res
    pos_weight = torch.tensor([min(30.0, (n_tot - n_pos) / max(1.0, n_pos))], device=device)
    opt = torch.optim.AdamW(res.parameters(), lr=lr, weight_decay=2e-2)

    best_auc = -1.0
    best_sd = {k: v.detach().cpu().clone() for k, v in res.state_dict().items()}

    for _ in range(epochs):
        res.train()
        for idx in torch.randperm(len(train_traces)).tolist():
            tr = train_traces[idx]
            h_t = tr["h_t"].to(device).unsqueeze(0)
            h_t0 = tr["h_t0"].to(device).unsqueeze(0)
            st = get_state_feat(tr, device)
            sc = tr["scalar_feat"].to(device).unsqueeze(0)
            y = get_target_labels(tr, target).to(device).unsqueeze(0)
            with torch.no_grad():
                spl, sdl, _ = olympus(h_t, h_t0, st, sc)
            opt.zero_grad(set_to_none=True)
            rpl, rdl, _ = res(h_t, h_t0, st, sc)
            loss = F.binary_cross_entropy_with_logits(spl + residual_scale * rpl, y, pos_weight=pos_weight)
            if use_depth and "label_depth" in tr:
                yd = tr["label_depth"].to(device)
                if bool((yd >= 0).any().item()):
                    loss = loss + depth_loss_weight * F.cross_entropy(
                        sdl[0] + residual_scale * rdl[0], yd, weight=depth_w, ignore_index=-100
                    )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(res.parameters(), 1.0)
            opt.step()

        pan_tmp = PantheonMoE({"d": res}, top_k=1, shared_expert=olympus, residual_scale=residual_scale).to(device)
        m = eval_pantheon(pan_tmp, val_traces, target, device=device)
        if m["auroc"] == m["auroc"] and m["auroc"] > best_auc:
            best_auc = m["auroc"]
            best_sd = {k: v.detach().cpu().clone() for k, v in res.state_dict().items()}

    res.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
    res.eval()
    return res


def train_prompt_router(
    pan: PantheonMoE,
    domain_trains: list[tuple[int, list[dict]]],
    *,
    domain_vals: list[tuple[int, list[dict]]] | None = None,
    steps: int = 60,
    lr: float = 5e-3,
    weight_decay: float = 1e-2,
    device: str = "cuda",
) -> None:
    """Train the lightweight prompt-anchor domain router with experts frozen."""
    for p in pan.experts.parameters():
        p.requires_grad_(False)
    if pan.shared_expert is not None:
        for p in pan.shared_expert.parameters():
            p.requires_grad_(False)
    pan.router_norm.requires_grad_(True)
    for p in pan.router.parameters():
        p.requires_grad_(True)

    opt = torch.optim.AdamW([pan.router_norm, *pan.router.parameters()], lr=lr, weight_decay=weight_decay)
    pairs = [(t["prompt_anchor"], dom_idx) for dom_idx, trs in domain_trains for t in trs]
    xs = torch.stack([x for x, _ in pairs]).to(device)
    ys = torch.tensor([y for _, y in pairs], dtype=torch.long, device=device)

    val_xs = val_ys = None
    if domain_vals:
        vpairs = [(t["prompt_anchor"], dom_idx) for dom_idx, trs in domain_vals for t in trs]
        if vpairs:
            val_xs = torch.stack([x for x, _ in vpairs]).to(device)
            val_ys = torch.tensor([y for _, y in vpairs], dtype=torch.long, device=device)

    best_acc = -1.0
    best_state = None
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        normed = xs.float() * torch.rsqrt(xs.float().pow(2).mean(-1, keepdim=True) + 1e-5) * pan.router_norm
        loss = F.cross_entropy(pan.router(normed), ys)
        loss.backward()
        opt.step()
        if val_xs is not None:
            with torch.no_grad():
                acc = float((pan.route(val_xs).argmax(-1) == val_ys).float().mean().item())
            if acc >= best_acc:
                best_acc = acc
                best_state = (
                    pan.router_norm.detach().cpu().clone(),
                    {k: v.detach().cpu().clone() for k, v in pan.router.state_dict().items()},
                )
    if best_state is not None:
        with torch.no_grad():
            pan.router_norm.copy_(best_state[0].to(device))
            pan.router.load_state_dict({k: v.to(device) for k, v in best_state[1].items()})


def _slice_done_traces(
    traces: list[dict],
    *,
    include_unclosed: bool = True,
    unclosed_max_tokens: int = 2048,
) -> list[dict]:
    out = []
    for tr in traces:
        ci = tr.get("think_close_idx")
        n_tot = int(tr["h_t"].shape[0])
        sf = tr.get("state_feat") if tr.get("state_feat") is not None else tr.get("gdn_feat")
        if ci is not None and int(ci) >= 16:
            L = min(int(ci), n_tot)
            if L < 16 or "label_done" not in tr:
                continue
            y = tr["label_done"][:L].clone()
            if float(y.sum().item()) < 1.0:
                continue
            out.append({
                "id": tr.get("id", ""),
                "h_t": tr["h_t"][:L],
                "h_t0": tr["h_t0"][:L],
                "state_feat": sf[:L] if sf is not None else torch.empty((L, 0)),
                "scalar_feat": tr["scalar_feat"][:L],
                "label_done": y,
                "is_unclosed_neg": False,
            })
        elif include_unclosed and ci is None and n_tot >= 64:
            L = min(int(unclosed_max_tokens), n_tot)
            out.append({
                "id": tr.get("id", ""),
                "h_t": tr["h_t"][:L],
                "h_t0": tr["h_t0"][:L],
                "state_feat": sf[:L] if sf is not None else torch.empty((L, 0)),
                "scalar_feat": tr["scalar_feat"][:L],
                "label_done": torch.zeros(L, dtype=torch.float32),
                "is_unclosed_neg": True,
            })
    return out


def train_convergence_head(
    train_traces: list[dict],
    val_traces: list[dict],
    *,
    epochs: int = 16,
    lr: float = 1e-3,
    bottleneck: int = 64,
    hidden: int = 96,
    include_unclosed: bool = True,
    device: str = "cuda",
) -> tuple[Expert | None, dict]:
    """Train unified Cross-Domain Delphi convergence oracle (strictly pre-`</think>`)."""
    tr_all = _slice_done_traces(train_traces, include_unclosed=include_unclosed)
    va_all = _slice_done_traces(val_traces, include_unclosed=include_unclosed)
    tr_closed = sum(1 for t in tr_all if not t.get("is_unclosed_neg", False))
    va_closed = sum(1 for t in va_all if not t.get("is_unclosed_neg", False))
    if tr_closed == 0 or va_closed == 0:
        return None, {"skipped": True, "reason": "no_closed_think_traces"}

    torch.manual_seed(0)
    d_model, gdn_dim = _infer_dims(tr_all)
    cfg = ExpertConfig(d_model=d_model, gdn_dim=gdn_dim, bottleneck=bottleneck, hidden=hidden, use_gru=True)
    model = Expert(cfg).to(device)

    n_pos = sum(float(t["label_done"].sum().item()) for t in tr_all)
    n_tot = sum(int(len(t["label_done"])) for t in tr_all)
    pos_w = torch.tensor([min(30.0, (n_tot - n_pos) / max(1.0, n_pos))], device=device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-2)

    @torch.no_grad()
    def _eval(trs: list[dict]) -> float:
        model.eval()
        ps, ys = [], []
        for t in trs:
            pl, _, _ = model(
                t["h_t"].to(device).unsqueeze(0),
                t["h_t0"].to(device).unsqueeze(0),
                get_state_feat(t, device),
                t["scalar_feat"].to(device).unsqueeze(0),
            )
            ps.append(torch.sigmoid(pl[0]).cpu())
            ys.append(t["label_done"].cpu())
        return auroc(torch.cat(ps), torch.cat(ys))

    best_auc = -1.0
    best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    for _ in range(epochs):
        model.train()
        for idx in torch.randperm(len(tr_all)).tolist():
            t = tr_all[idx]
            opt.zero_grad(set_to_none=True)
            pl, _, _ = model(
                t["h_t"].to(device).unsqueeze(0),
                t["h_t0"].to(device).unsqueeze(0),
                get_state_feat(t, device),
                t["scalar_feat"].to(device).unsqueeze(0),
            )
            loss = F.binary_cross_entropy_with_logits(pl, t["label_done"].to(device).unsqueeze(0), pos_weight=pos_w)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        auc = _eval(va_all)
        if auc == auc and auc > best_auc:
            best_auc = auc
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(device) for k, v in best_sd.items()})
    model.eval()
    return model, {
        "train_traces": len(tr_all),
        "train_closed": tr_closed,
        "train_unclosed_neg": len(tr_all) - tr_closed,
        "val_traces": len(va_all),
        "val_closed": va_closed,
        "val_unclosed_neg": len(va_all) - va_closed,
        "auroc": round(best_auc, 4),
    }


def train_pantheon_bundle(
    domain_traces: dict[str, list[dict]],
    out_dir: str | Path,
    *,
    router_anchors: dict[str, list[dict]] | None = None,
    val_frac: float = 0.25,
    epochs_olympus: int = 16,
    epochs_spec: int = 12,
    epochs_done: int = 16,
    train_residual_scale: float = 0.5,
    depth_loss_weight: float = 0.25,
    balance_depth_classes: bool = True,
    include_unclosed_done: bool = True,
    auto_calibrate: bool = True,
    device: str = "cuda",
) -> dict:
    """End-to-end one-call training of Olympus + N-Expert PantheonMoE + Delphi convergence oracle."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    names = list(domain_traces.keys())
    dom_tr: dict[str, list[dict]] = {}
    dom_va: dict[str, list[dict]] = {}
    for name in names:
        dom_tr[name], dom_va[name] = split_traces(domain_traces[name], val_frac=val_frac)

    all_tr = [x for n in names for x in dom_tr[n]]
    all_va = [x for n in names for x in dom_va[n]]
    min_unit_tokens = int(all_tr[0].get("min_unit_tokens", 8)) if all_tr else 8
    domain_quantiles = compute_domain_think_quantiles(dom_tr)
    summary: dict = {
        "experts": names,
        "min_unit_tokens": min_unit_tokens,
        "domain_think_quantiles": domain_quantiles,
        "targets": {},
    }

    for target, tag in (("label_strict_pre", "strict_pre"), ("label_onset", "onset")):
        has_trained_depth = (
            target == "label_strict_pre" and depth_loss_weight > 0.0 and _has_depth_labels(all_tr)
        )
        olympus, oly_m = train_olympus(
            all_tr,
            all_va,
            target=target,
            epochs=epochs_olympus,
            depth_loss_weight=depth_loss_weight,
            balance_depth_classes=balance_depth_classes,
            device=device,
        )
        oly_per = {n: eval_expert(olympus, dom_va[n], target, device=device) for n in names}

        experts: dict[str, Expert] = {}
        active_specs: list[str] = []
        for n in names:
            tr_bt = sum(len(_event_indices(x, target)) for x in dom_tr[n])
            va_bt = sum(len(_event_indices(x, target)) for x in dom_va[n])
            if tr_bt >= 2 and va_bt >= 1:
                exp = train_residual_specialist(
                    olympus,
                    dom_tr[n],
                    dom_va[n],
                    target=target,
                    residual_scale=train_residual_scale,
                    epochs=epochs_spec,
                    depth_loss_weight=depth_loss_weight,
                    balance_depth_classes=balance_depth_classes,
                    device=device,
                )
                chk = PantheonMoE({n: exp}, top_k=1, shared_expert=olympus, residual_scale=train_residual_scale).to(device)
                m_chk = eval_pantheon(chk, dom_va[n], target, device=device)
                if m_chk["auroc"] == m_chk["auroc"] and m_chk["auroc"] >= oly_per[n]["auroc"] - 0.002:
                    active_specs.append(n)
                else:
                    torch.nn.init.zeros_(exp.head_pull.weight)
                    torch.nn.init.zeros_(exp.head_pull.bias)
                    torch.nn.init.zeros_(exp.head_depth.weight)
                    torch.nn.init.zeros_(exp.head_depth.bias)
            else:
                exp = Expert(
                    ExpertConfig(
                        d_model=olympus.cfg.d_model,
                        gdn_dim=olympus.cfg.gdn_dim,
                        bottleneck=32,
                        hidden=48,
                        use_gru=olympus.cfg.use_gru,
                    )
                ).to(device)
                torch.nn.init.zeros_(exp.head_pull.weight)
                torch.nn.init.zeros_(exp.head_pull.bias)
                torch.nn.init.zeros_(exp.head_depth.weight)
                torch.nn.init.zeros_(exp.head_depth.bias)
                exp.eval()
            experts[n] = exp

        pan = PantheonMoE(
            experts, top_k=min(2, len(names)), shared_expert=olympus, residual_scale=train_residual_scale
        ).to(device)
        if router_anchors is not None:
            r_tr_list = []
            r_va_list = []
            for i, n in enumerate(names):
                anchors = list(router_anchors[n])
                # Deterministic interleaved 80/20 split preserves stratum mix (e.g. prose + docstring/bugfix)
                a_va = [a for idx, a in enumerate(anchors) if idx % 5 == 0]
                a_tr = [a for idx, a in enumerate(anchors) if idx % 5 != 0]
                r_tr_list.append((i, a_tr))
                r_va_list.append((i, a_va))
            train_prompt_router(pan, r_tr_list, domain_vals=r_va_list, steps=200, lr=5e-3, weight_decay=2e-2, device=device)
            pan.eval()
            val_xs = torch.stack([tr["prompt_anchor"] for _, trs in r_va_list for tr in trs]).to(device)
            val_ys = torch.tensor([i for i, trs in r_va_list for _ in trs], dtype=torch.long, device=device)
            with torch.no_grad():
                r_top1 = float((pan.route(val_xs).argmax(-1) == val_ys).float().mean().item())
        else:
            train_prompt_router(pan, [(i, dom_tr[n]) for i, n in enumerate(names)], device=device)
            pan.eval()
            val_xs = torch.stack([tr["prompt_anchor"] for n in names for tr in dom_va[n]]).to(device)
            val_ys = torch.tensor([i for i, n in enumerate(names) for _ in dom_va[n]], dtype=torch.long, device=device)
            with torch.no_grad():
                r_probs = pan.route(val_xs)
                r_top1 = float((r_probs.argmax(-1) == val_ys).float().mean().item())

        if auto_calibrate:
            best_tk, best_sc, pan_all = calibrate_pantheon(pan, all_va, target, device=device)
        else:
            best_tk, best_sc = pan.top_k, pan.residual_scale
            pan_all = eval_pantheon(pan, all_va, target, device=device)

        pan.save_bundle(
            out / tag,
            tag=tag,
            extra_meta={
                "router_top1": round(r_top1, 4),
                "has_trained_depth": has_trained_depth,
                "min_unit_tokens": min_unit_tokens,
            },
        )
        # Round-trip verification
        pan_rt = PantheonMoE.load_bundle(out / tag, device=device)
        rt_m = eval_pantheon(pan_rt, all_va, target, device=device)
        if pan_all["auroc"] == pan_all["auroc"]:
            assert abs(rt_m["auroc"] - pan_all["auroc"]) < 1e-4, "Bundle round-trip mismatch!"

        summary["targets"][tag] = {
            "olympus_all": oly_m,
            "pantheon_all": pan_all,
            "top_k": best_tk,
            "residual_scale": best_sc,
            "router_top1": round(r_top1, 4),
            "has_trained_depth": has_trained_depth,
            "active_specialists": active_specs,
        }

    done_model, done_m = train_convergence_head(
        all_tr, all_va, epochs=epochs_done, include_unclosed=include_unclosed_done, device=device
    )
    if done_model is not None:
        conv_path = out / "delphi.safetensors"
        done_model.save(conv_path)
        conv_meta_path = conv_path.with_suffix(".json")
        with open(conv_meta_path) as f:
            conv_meta = json.load(f)
        conv_meta["domain_think_quantiles"] = domain_quantiles
        with open(conv_meta_path, "w") as f:
            json.dump(conv_meta, f, indent=2)
    summary["delphi"] = done_m
    summary["convergence"] = done_m

    with open(out / "pantheon_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    return summary
