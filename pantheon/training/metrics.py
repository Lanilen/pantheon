"""Evaluation metrics, trace-level splitting, and automatic `(top_k, residual_scale)` calibration."""
from __future__ import annotations

import torch

from pantheon.model import Expert, PantheonMoE


def auroc(scores: torch.Tensor, labels: torch.Tensor) -> float:
    """Exact trapezoidal ROC-AUC."""
    order = torch.argsort(scores, descending=True)
    y = labels[order]
    n_pos = float(y.sum().item())
    n_neg = float((1.0 - y).sum().item())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    tps = torch.cumsum(y, dim=0)
    fps = torch.cumsum(1.0 - y, dim=0)
    tpr = torch.cat([torch.zeros(1), tps / n_pos])
    fpr = torch.cat([torch.zeros(1), fps / n_neg])
    trap = getattr(torch, "trapezoid", torch.trapz)
    return float(trap(tpr, fpr).item())


def recall_at_fpr(scores: torch.Tensor, labels: torch.Tensor, max_fpr: float = 0.05) -> tuple[float, float]:
    neg = scores[labels < 0.5]
    pos = scores[labels >= 0.5]
    if len(neg) == 0 or len(pos) == 0:
        return float("nan"), 0.5
    thr = float(torch.quantile(neg, 1.0 - max_fpr).item())
    rec = float((pos >= thr).float().mean().item())
    return rec, thr


def split_traces(traces: list[dict], val_frac: float = 0.25) -> tuple[list[dict], list[dict]]:
    """Stratified trace-level split (never splits tokens of one trace across train and val)."""
    pos = [t for t in traces if len(t.get("bt_tok_indices", ())) > 0]
    neg = [t for t in traces if len(t.get("bt_tok_indices", ())) == 0]
    nv_p = max(1, int(round(len(pos) * val_frac))) if len(pos) >= 2 else 0
    nv_n = max(1, int(round(len(neg) * val_frac))) if len(neg) >= 2 else 0
    val = pos[:nv_p] + neg[:nv_n]
    train = pos[nv_p:] + neg[nv_n:]
    if not val and len(traces) >= 2:
        val, train = traces[:1], traces[1:]
    return train, val


def get_state_feat(tr: dict, device: str) -> torch.Tensor | None:
    """Read `state_feat` (or legacy `gdn_feat`) cleanly, returning None if empty."""
    sf = tr.get("state_feat")
    if sf is None:
        sf = tr.get("gdn_feat")
    if sf is None or sf.numel() == 0 or sf.shape[-1] == 0:
        return None
    return sf.to(device).unsqueeze(0)


def get_target_labels(tr: dict, target_key: str) -> torch.Tensor:
    if target_key in tr:
        return tr[target_key]
    n = int(tr["h_t"].shape[0])
    y = torch.zeros(n, dtype=torch.float32)
    if target_key == "label_strict_pre":
        for t1 in tr.get("bt_tok_indices", ()):
            lo, hi = max(0, t1 - 6), max(0, t1)
            if hi > lo:
                y[lo:hi] = 1.0
        return y
    raise KeyError(f"Unknown target_key: {target_key!r}")


def _summarize_events(
    per_trace_probs: list[tuple[torch.Tensor, list[int]]],
    thr5: float,
) -> tuple[int, int, float]:
    hits = 0
    total = 0
    leads: list[int] = []
    for probs, bt_idxs in per_trace_probs:
        for t1 in bt_idxs:
            total += 1
            lo = max(0, t1 - 8)
            hi = min(len(probs), t1 + 4)
            idx_hits = (probs[lo:hi] >= thr5).nonzero(as_tuple=False).flatten()
            if len(idx_hits) > 0:
                hits += 1
                leads.append(t1 - (lo + int(idx_hits[0].item())))
    mean_lead = round(sum(leads) / max(1, len(leads)), 2) if leads else 0.0
    return hits, total, mean_lead


def _event_indices(tr: dict, target_key: str) -> list[int]:
    if target_key == "label_strict_pre" and "strict_bt_tok_indices" in tr:
        return list(tr["strict_bt_tok_indices"])
    return list(tr.get("bt_tok_indices", []))


def _summarize_depth(preds: list[torch.Tensor], targets: list[torch.Tensor]) -> dict:
    if not preds:
        return {}
    p = torch.cat(preds)
    y = torch.cat(targets)
    acc = float((p == y).float().mean().item())
    per_cls = []
    pred_dist = {}
    for c in (0, 1, 2):
        pred_dist[str(c)] = int((p == c).sum().item())
        mc = y == c
        if bool(mc.any().item()):
            per_cls.append(float((p[mc] == c).float().mean().item()))
    return {
        "depth_acc": round(acc, 4),
        "depth_macro_acc": round(sum(per_cls) / max(1, len(per_cls)), 4),
        "depth_pred_dist": pred_dist,
        "depth_n": int(len(y)),
    }


@torch.no_grad()
def eval_expert(model: Expert, traces: list[dict], target_key: str, device: str = "cpu") -> dict:
    """Evaluate a single `Expert` on held-out traces."""
    model.eval()
    all_scores, all_labels, per_trace = [], [], []
    depth_preds, depth_tgts = [], []
    for tr in traces:
        h_t = tr["h_t"].to(device).unsqueeze(0)
        h_t0 = tr["h_t0"].to(device).unsqueeze(0)
        st = get_state_feat(tr, device)
        sc = tr["scalar_feat"].to(device).unsqueeze(0)
        pl, dl, _ = model(h_t, h_t0, st, sc)
        probs = torch.sigmoid(pl[0]).cpu()
        labels = get_target_labels(tr, target_key).cpu()
        all_scores.append(probs)
        all_labels.append(labels)
        per_trace.append((probs, _event_indices(tr, target_key)))
        if target_key == "label_strict_pre" and "label_depth" in tr:
            yd = tr["label_depth"].cpu()
            mask = yd >= 0
            if mask.any():
                depth_preds.append(dl[0].cpu().argmax(-1)[mask])
                depth_tgts.append(yd[mask])

    scores = torch.cat(all_scores)
    labels = torch.cat(all_labels)
    auc = auroc(scores, labels)
    rec5, thr5 = recall_at_fpr(scores, labels, max_fpr=0.05)
    hits, total, lead = _summarize_events(per_trace, thr5)
    out = {
        "auroc": round(auc, 4),
        "token_recall_at_5pct_fpr": round(rec5, 4),
        "thr_5pct_fpr": round(thr5, 4),
        "event_recall_at_5pct_fpr": round(hits / max(1, total), 4),
        "events": f"{hits}/{total}",
        "mean_lead_tokens": lead,
        "pos_rate": round(float(labels.mean().item()), 5),
    }
    out.update(_summarize_depth(depth_preds, depth_tgts))
    return out


@torch.no_grad()
def eval_pantheon(
    pan: PantheonMoE,
    traces: list[dict],
    target_key: str,
    device: str = "cpu",
    forced_expert: str | None = None,
) -> dict:
    """Evaluate a routed `PantheonMoE` on held-out traces."""
    pan.eval()
    all_scores, all_labels, per_trace = [], [], []
    route_sum = torch.zeros(len(pan.expert_names))
    depth_preds, depth_tgts = [], []
    for tr in traces:
        h_t = tr["h_t"].to(device).unsqueeze(0)
        h_t0 = tr["h_t0"].to(device).unsqueeze(0)
        st = get_state_feat(tr, device)
        sc = tr["scalar_feat"].to(device).unsqueeze(0)
        anchor = tr["prompt_anchor"].to(device).unsqueeze(0)
        pl, dl, _, w = pan(h_t, h_t0, st, sc, prompt_anchor=anchor, forced_expert=forced_expert)
        probs = torch.sigmoid(pl[0]).cpu()
        labels = get_target_labels(tr, target_key).cpu()
        all_scores.append(probs)
        all_labels.append(labels)
        per_trace.append((probs, _event_indices(tr, target_key)))
        route_sum += w[0].detach().cpu()
        if target_key == "label_strict_pre" and "label_depth" in tr:
            yd = tr["label_depth"].cpu()
            mask = yd >= 0
            if mask.any():
                depth_preds.append(dl[0].cpu().argmax(-1)[mask])
                depth_tgts.append(yd[mask])

    scores = torch.cat(all_scores)
    labels = torch.cat(all_labels)
    auc = auroc(scores, labels)
    rec5, thr5 = recall_at_fpr(scores, labels, max_fpr=0.05)
    hits, total, lead = _summarize_events(per_trace, thr5)
    mean_w = [round(float(x), 3) for x in (route_sum / max(1, len(traces))).tolist()]
    out = {
        "auroc": round(auc, 4),
        "token_recall_at_5pct_fpr": round(rec5, 4),
        "thr_5pct_fpr": round(thr5, 4),
        "event_recall_at_5pct_fpr": round(hits / max(1, total), 4),
        "events": f"{hits}/{total}",
        "mean_lead_tokens": lead,
        "mean_route_weights": mean_w,
    }
    out.update(_summarize_depth(depth_preds, depth_tgts))
    return out


def calibrate_pantheon(
    pan: PantheonMoE,
    val_traces: list[dict],
    target_key: str,
    *,
    top_k_candidates: tuple[int, ...] = (1, 2),
    scale_candidates: tuple[float, ...] = (0.05, 0.10, 0.15, 0.20, 0.30, 0.50),
    device: str = "cpu",
) -> tuple[int, float, dict]:
    """Select the highest-AUROC `(top_k, residual_scale)` operating point on validation traces."""
    n_exp = len(pan.expert_names)
    best_score = -1.0
    best_cfg = (pan.top_k, pan.residual_scale)
    best_metrics: dict = {}

    for tk in top_k_candidates:
        eff_tk = min(int(tk), n_exp)
        for sc in scale_candidates:
            pan.top_k = eff_tk
            pan.residual_scale = float(sc)
            m = eval_pantheon(pan, val_traces, target_key, device=device)
            auc = m["auroc"]
            if auc == auc and auc > best_score:
                best_score = auc
                best_cfg = (eff_tk, float(sc))
                best_metrics = m

    pan.top_k, pan.residual_scale = best_cfg
    return best_cfg[0], best_cfg[1], best_metrics
