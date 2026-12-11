#!/usr/bin/env python3
"""Generate publication-grade figures for Pantheon documentation (`docs/assets/*.png`).

All numbers match verified experimental outputs on Qwen/Qwen3.5-0.8B (Vulkan BF16,
strict closed-think grading, 100% frozen backbone).
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT_DIR = Path(__file__).resolve().parent

# Consistent modern light-theme publication palette (readable on GitHub light & dark!)
BG = "#FFFFFF"
PANEL = "#F8FAFC"
BORDER = "#CBD5E1"
TEXT = "#0F172A"
MUTED = "#475569"
BLUE = "#2563EB"
INDIGO = "#4F46E5"
TEAL = "#0D9488"
AMBER = "#D97706"
RED = "#DC2626"
SLATE = "#64748B"
PURPLE = "#7C3AED"
GREEN = "#16A34A"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": BORDER,
    "axes.linewidth": 0.9,
    "figure.facecolor": BG,
    "axes.facecolor": BG,
    "savefig.facecolor": BG,
    "text.color": TEXT,
    "axes.labelcolor": TEXT,
    "xtick.color": TEXT,
    "ytick.color": TEXT,
})


def _box(ax, x, y, w, h, title, subtitle="", fc="#EFF6FF", ec=BLUE, title_color=TEXT, lw=1.6, title_size=10, sub_size=8.2):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.012,rounding_size=0.018",
        facecolor=fc, edgecolor=ec, linewidth=lw,
    )
    ax.add_patch(patch)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.65, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold", color=title_color)
        ax.text(x + w / 2, y + h * 0.28, subtitle, ha="center", va="center",
                fontsize=sub_size, color=MUTED, linespacing=1.22)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=title_size, fontweight="bold", color=title_color)


def _arrow(ax, x1, y1, x2, y2, color=MUTED, lw=1.6, rad=0.0, ls="-"):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=6,head_width=3.5",
        color=color, linewidth=lw, linestyle=ls,
        connectionstyle=f"arc3,rad={rad}",
    )
    ax.add_patch(arr)


# ---------------------------------------------------------------------------
# Figure 1: Pantheon Architecture Diagram
# ---------------------------------------------------------------------------
def fig_architecture() -> None:
    fig, ax = plt.subplots(figsize=(12.0, 6.4), dpi=200)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    ax.text(0.5, 0.96, "Pantheon v2 + Delphi: Plug-In Metacognitive Supervision Architecture",
            ha="center", va="center", fontsize=14.5, fontweight="bold", color=TEXT)
    ax.text(0.5, 0.915, "100% Frozen Backbone  •  10.69 MiB GGUF v3 Sidecar (2.79M total / ~780K active params)  •  288 B/tok GPU→CPU Telemetry",
            ha="center", va="center", fontsize=9.5, color=MUTED)

    # Row 1: Frozen Backbone -> Router (left) & Telemetry (right), no box crossing!
    _box(ax, 0.03, 0.70, 0.29, 0.16,
         "Frozen Backbone (Qwen3.5)",
         "Layer ~1/3: Anchor h_anchor (prompt)\nLayer ~2/3: Monitor h_t (each step)\nHybrid GDN: 2-stage GPU reduction",
         fc="#F1F5F9", ec=SLATE, title_size=10.5)

    _box(ax, 0.38, 0.70, 0.27, 0.16,
         "12-Way Prompt Router",
         "Runs once after prefill\nSelects top-k Dodekatheon experts\n+ per-domain guardrails",
         fc="#EEF2FF", ec=INDIGO, title_color=INDIGO)

    _box(ax, 0.70, 0.70, 0.27, 0.16,
         "Per-Step Telemetry x_t",
         "[h_t, Δh_t, h_t − h_t0,\n 4×N_lin GDN feats, 6 scalars]",
         fc="#F0FDF4", ec=TEAL, title_color=TEAL)

    # Backbone -> Router (straight) and Backbone -> Telemetry (clean orthogonal bus below Row 1)
    _arrow(ax, 0.32, 0.78, 0.38, 0.78, color=INDIGO)
    ax.plot([0.175, 0.175, 0.835, 0.835], [0.70, 0.655, 0.655, 0.692], color=TEAL, lw=1.6)
    _arrow(ax, 0.835, 0.665, 0.835, 0.70, color=TEAL, lw=1.6)

    # Row 2: Three Probes
    _box(ax, 0.04, 0.38, 0.29, 0.21,
         "Stage 1: strict_pre MoE",
         "Olympus (171K) + α·top-2 Specialists\nArms crystallization window (t1)\n+ 3-class rewind depth head (0/1/2)\n~5.9 tok mean lead time",
         fc="#EFF6FF", ec=BLUE, title_color=BLUE)

    _box(ax, 0.36, 0.38, 0.28, 0.21,
         "Stage 2: onset MoE + Filters",
         "Olympus (171K) + α·top-1 Specialist\nConfirms backtrack inside [t1, t2]\n+ lexical / substantive / code guard\nAUROC 0.9907 (310/310 events)",
         fc="#FEF3C7", ec=AMBER, title_color="#B45309")

    _box(ax, 0.67, 0.38, 0.30, 0.21,
         "Delphi Convergence Oracle",
         "Standalone GRU Probe (171K)\nAUROC 0.9953 (with unclosed negs)\n3-token streak -> clean </think>\nContinuous low / medium / high knob",
         fc="#F5F3FF", ec=PURPLE, title_color=PURPLE)

    # Arrows into Row 2
    _arrow(ax, 0.46, 0.70, 0.18, 0.59, color=INDIGO, lw=1.4)
    _arrow(ax, 0.51, 0.70, 0.49, 0.59, color=INDIGO, lw=1.4)
    _arrow(ax, 0.74, 0.70, 0.24, 0.59, color=TEAL, lw=1.25, ls="--")
    _arrow(ax, 0.79, 0.70, 0.53, 0.59, color=TEAL, lw=1.25, ls="--")
    _arrow(ax, 0.85, 0.70, 0.83, 0.59, color=TEAL, lw=1.4)

    # Stage 1 -> Stage 2 arrow
    _arrow(ax, 0.33, 0.485, 0.36, 0.485, color=BLUE, lw=1.8)

    # Row 3: Actions
    _box(ax, 0.04, 0.07, 0.42, 0.21,
         "Structural BoundaryStack & CodeBlockTracker",
         "• Tracks fenced & unfenced code blocks (zero mid-code landings)\n• artemis/hephaestus: deferred --code-splice-only + --code-strict-guard\n• Truncates attention KV cache cleanly back to checkpoint t0\n• Dynamic step2 + 1.5× cooloff temp escalation on rw ≥ 2",
         fc="#ECFEFF", ec=TEAL, title_color="#0F766E", sub_size=8.0)

    _box(ax, 0.49, 0.07, 0.22, 0.21,
         "Norm-Preserved GDN\nCarryover",
         "S_new = blend(S_t0, S_t2)\nscaled to ||S_t0||_F\nvia GDNHeadGates (288p)\nconv_state hard-reset to t0",
         fc="#FEF2F2", ec=RED, title_color=RED, sub_size=7.9)

    _box(ax, 0.74, 0.07, 0.23, 0.21,
         "Clean </think> Injection",
         "Wait for line/paragraph break\nEmit </think>\\n\\n + cooloff t=0\n81.1% precision on Base\n-81% KV on Delphi items",
         fc="#F5F3FF", ec=PURPLE, title_color=PURPLE, sub_size=8.0)

    _arrow(ax, 0.18, 0.38, 0.20, 0.28, color=BLUE)
    _arrow(ax, 0.49, 0.38, 0.36, 0.28, color=AMBER)
    _arrow(ax, 0.52, 0.38, 0.59, 0.28, color=RED)
    _arrow(ax, 0.82, 0.38, 0.85, 0.28, color=PURPLE)

    fig.tight_layout(pad=0.4)
    fig.savefig(OUT_DIR / "pantheon_architecture.png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2: 2x2 Factorial Accuracy + KV Cache Pareto Frontier (n=400, 32K)
# ---------------------------------------------------------------------------
def fig_factorial_and_kv() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=200, gridspec_kw={"width_ratios": [1.35, 1.0]})

    suites = ["MATH-500", "GSM8K", "BBH-TSO", "MBPP+", "Macro\n(n=400)"]
    x = np.arange(len(suites))
    w = 0.16

    arms = [
        ("Ref 2K Non-Think",       [26, 42, 34, 26, 32.0], "#94A3B8"),
        ("Col 1: Base 32K Think",  [7,  14, 42, 28, 22.75], RED),
        ("Col 3: Base + Pantheon", [19, 30, 58, 21, 32.0], AMBER),
        ("Col 2: +Loop (t=0.0)",   [43, 62, 60, 25, 47.5], TEAL),
        ("Col 4 v2: Prod (All)",   [44, 64, 61, 25, 48.5], BLUE),
    ]

    for idx, (label, vals, color) in enumerate(arms):
        offset = (idx - 2) * w
        bars = ax1.bar(x + offset, vals, w, label=label, color=color, edgecolor="white", linewidth=0.6)
        if idx in (1, 4):
            for b, v in zip(bars, vals):
                txt = f"{v:.1f}" if v % 1 else f"{int(v)}"
                ax1.text(b.get_x() + b.get_width() / 2, v + 1.1, txt,
                         ha="center", va="bottom", fontsize=7.6,
                         fontweight="bold" if idx == 4 else "normal",
                         color=color)

    ax1.set_xticks(x)
    ax1.set_xticklabels(suites, fontsize=9.5, fontweight="bold")
    ax1.set_ylabel("Strict Closed-Think Accuracy (%)", fontsize=10, fontweight="bold")
    ax1.set_ylim(0, 74)
    ax1.grid(axis="y", linestyle="--", alpha=0.35, color=BORDER)
    ax1.set_axisbelow(True)
    ax1.set_title("A. Reserved n=400 (32K) Accuracy by Suite", fontsize=11.5, fontweight="bold", pad=10)
    ax1.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor=PANEL, edgecolor=BORDER)

    # Panel B: KV Cache vs Macro Accuracy Pareto
    pts = [
        ("Col 1: Base 32K",        25.240, 22.75, RED,    (  6,   9), "left"),
        ("Col 3: Base+Pantheon",   22.465, 32.00, AMBER,  (  6,   9), "left"),
        ("Col 2: +Loop",            7.897, 47.50, TEAL,   (-10,  10), "right"),
        ("Col 4 (t=0.0)",           6.501, 47.50, INDIGO, ( -8, -24), "right"),
        ("Col 4 (t=0.4 static)",    3.922, 47.25, PURPLE, (  8, -19), "left"),
        ("Col 4 v2 (Prod)",         6.860, 48.50, BLUE,   (  8,  10), "left"),
        ("Ref: 2K Non-Think",       1.020, 32.00, SLATE,  ( -9,   0), "right"),
    ]

    # Progression arrow Base -> Col 4 v2
    ax2.annotate("", xy=(7.3, 48.2), xytext=(24.5, 23.6),
                 arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.6, ls="--", alpha=0.45, connectionstyle="arc3,rad=0.18"))
    ax2.text(17.8, 39.5, "+25.75 pp accuracy\n−73% mean KV cache",
             ha="center", va="center", fontsize=8.8, fontweight="bold", color=BLUE,
             bbox=dict(boxstyle="round,pad=0.3", fc="#EFF6FF", ec=BLUE, alpha=0.9))

    for label, kv_k, acc, color, (dx, dy), ha in pts:
        size = 165 if "v2" in label else 85
        marker = "*" if "v2" in label else "o"
        ax2.scatter(kv_k, acc, s=size, color=color, marker=marker, zorder=5, edgecolors="white", linewidth=0.9)
        ax2.annotate(label, (kv_k, acc), xytext=(dx, dy), textcoords="offset points",
                     ha=ha, va="center",
                     fontsize=8.1, fontweight="bold" if "v2" in label else "normal", color=color,
                     arrowprops=dict(arrowstyle="-", color=color, lw=0.7, alpha=0.6) if abs(dy) >= 18 else None)

    ax2.set_xlabel("Mean KV Cache Length (×1,000 tokens, lower is better)", fontsize=9.8, fontweight="bold")
    ax2.set_ylabel("Macro Accuracy (%)", fontsize=10, fontweight="bold")
    ax2.set_xlim(-2.2, 28.0)
    ax2.set_ylim(18, 54.5)
    ax2.invert_xaxis()  # Better (smaller KV) to the right -> upper-right is Pareto optimal!
    ax2.grid(True, linestyle="--", alpha=0.35, color=BORDER)
    ax2.set_axisbelow(True)
    ax2.set_title("B. Accuracy vs KV Efficiency (Upper-Right = Better)", fontsize=11.5, fontweight="bold", pad=10)

    fig.suptitle("Qwen3.5-0.8B (100% Frozen Backbone) — Plug-In +Loop (10.0 MiB) × Pantheon v2 + Delphi (10.7 MiB)",
                 fontsize=12.5, fontweight="bold", y=0.99)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(OUT_DIR / "factorial_2x2_and_kv.png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3: Rewind × Temperature Crossover & Code Routing Diagnostic
# ---------------------------------------------------------------------------
def fig_thermal_and_code() -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.9), dpi=200)

    # Panel A: Paired accuracy delta vs Col 4 t=0.0 across rewind buckets
    buckets = ["rw = 0\n(clean traces)", "rw = 1\n(single nudge)", "rw ≥ 2\n(stuck chains)"]
    x = np.arange(len(buckets))
    w = 0.32

    # Uniform t=0.6 vs t=0.0 (n=400 paired: rw=0 -0.8, rw=1-2 -18.0, rw>=3 +4.8)
    # Col 4 v2 step2+1.5x vs t=0.0 (n=400 paired: rw=0 -0.4, rw=1 0.0, rw>=2 +5.8)
    static_t06 = [-0.8, -18.0, +4.8]
    step2_v2   = [-0.4,   0.0, +5.8]

    b1 = ax1.bar(x - w / 2, static_t06, w, label="Uniform Static Heat (t=0.6, rw 1–2 / ≥3)", color=RED, alpha=0.85, edgecolor="white")
    b2 = ax1.bar(x + w / 2, step2_v2,   w, label="Dynamic step2 + 1.5× Cooloff (Col 4 v2)", color=BLUE, edgecolor="white")
    ax1.axhline(0, color=TEXT, linewidth=1.0)

    for bars, col in [(b1, RED), (b2, BLUE)]:
        for b in bars:
            v = b.get_height()
            va = "bottom" if v >= 0 else "top"
            dy = 0.45 if v >= 0 else -0.55
            ax1.text(b.get_x() + b.get_width() / 2, v + dy, f"{v:+.1f} pp",
                     ha="center", va=va, fontsize=8.5, fontweight="bold", color=col)

    ax1.set_xticks(x)
    ax1.set_xticklabels(buckets, fontsize=9.2, fontweight="bold")
    ax1.set_ylabel("Accuracy Δ vs Greedy Col 4 t=0.0 (pp)", fontsize=9.8, fontweight="bold")
    ax1.set_ylim(-22, 10)
    ax1.grid(axis="y", linestyle="--", alpha=0.35, color=BORDER)
    ax1.set_axisbelow(True)
    ax1.set_title("A. Rewind × Temperature Crossover (n=400 Paired)", fontsize=11.2, fontweight="bold", pad=10)
    ax1.legend(loc="lower right", fontsize=8.1, frameon=True, facecolor=PANEL, edgecolor=BORDER)

    # Panel B: Mixed-Skill Code Routing Ablation (v2 Athena vs v2.1 Artemis/Hephaestus)
    labels = [
        "HE+ Stock\n(Think)",
        "HE+ WSP\n(Edited)",
        "HE+ v2\n(athena)",
        "HE+ v2.1\n(artemis)",
        "HE+ Union\n(disjoint)",
        "HEPack v2\n(mixed)",
        "HEPack v2.1\n(hephaest.)",
        "HEPack\nUnion",
    ]
    vals = [14.0, 22.7, 23.17, 17.68, 27.44, 12.20, 12.20, 15.85]
    cols = [SLATE, AMBER, BLUE, PURPLE, TEAL, BLUE, PURPLE, GREEN]

    x2 = np.arange(len(labels))
    bars2 = ax2.bar(x2, vals, width=0.62, color=cols, edgecolor="white", linewidth=0.7)
    ax2.axvline(4.5, color=BORDER, linestyle="--", linewidth=1.2)
    ax2.text(2.0, 31.2, "HumanEval+ (EvalPlus, n=164)", ha="center", fontsize=8.8, fontweight="bold", color=BLUE)
    ax2.text(6.0, 31.2, "HumanEvalPack\n(n=164)", ha="center", fontsize=8.5, fontweight="bold", color=GREEN)

    for b, v, c in zip(bars2, vals, cols):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.65, f"{v:.1f}%",
                 ha="center", va="bottom", fontsize=7.9, fontweight="bold", color=c)

    ax2.set_xticks(x2)
    ax2.set_xticklabels(labels, fontsize=7.2, fontweight="bold")
    ax2.set_ylabel("Pass@1 Accuracy (%)", fontsize=9.8, fontweight="bold")
    ax2.set_ylim(0, 35)
    ax2.grid(axis="y", linestyle="--", alpha=0.35, color=BORDER)
    ax2.set_axisbelow(True)
    ax2.set_title("B. Mixed-Skill Code Routing: v2 vs v2.1 (16K)", fontsize=11.2, fontweight="bold", pad=10)

    fig.tight_layout(pad=1.0)
    fig.savefig(OUT_DIR / "rewind_thermal_crossover.png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 4: 2-Stage Rewind, Crystallization & GDN Carryover Timeline
# ---------------------------------------------------------------------------
def fig_rewind_timeline() -> None:
    fig, ax = plt.subplots(figsize=(11.8, 4.4), dpi=200)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 10)
    ax.axis("off")

    ax.text(50, 9.45, "Two-Stage Crystallization, KV Cache Excision & Norm-Preserved GDN Carryover",
            ha="center", va="center", fontsize=13.5, fontweight="bold", color=TEXT)
    ax.text(50, 8.75, "Dead-end tokens are erased from attention KV back to t0, while the corrective lesson rides forward in recurrent GDN state",
            ha="center", va="center", fontsize=9.2, color=MUTED)

    # Top track: Attention KV Cache Timeline (y = 5.4..7.4)
    ax.text(1.5, 7.65, "Attention KV Cache (Hard Truncated to t0)", fontsize=9.5, fontweight="bold", color=BLUE)

    # Prefix [0..26]
    ax.add_patch(FancyBboxPatch((2, 5.55), 24, 1.55, boxstyle="round,pad=0.1,rounding_size=0.25",
                                facecolor="#DBEAFE", edgecolor=BLUE, lw=1.5))
    ax.text(14, 6.32, "Committed Prefix\n(0 .. t0)", ha="center", va="center", fontsize=9, fontweight="bold", color=BLUE)

    # Dead-end branch [26..56]
    ax.add_patch(FancyBboxPatch((27, 5.55), 29, 1.55, boxstyle="round,pad=0.1,rounding_size=0.25",
                                facecolor="#FEE2E2", edgecolor=RED, lw=1.4, linestyle="--"))
    ax.text(41.5, 6.32, "Polluting Dead-End Branch\n(t0 .. t1)  —  EXCISED FROM KV", ha="center", va="center",
            fontsize=8.6, fontweight="bold", color=RED)

    # Crystallization window [56..74]
    ax.add_patch(FancyBboxPatch((57, 5.55), 17, 1.55, boxstyle="round,pad=0.1,rounding_size=0.25",
                                facecolor="#FEF3C7", edgecolor=AMBER, lw=1.5))
    ax.text(65.5, 6.32, "Crystallization\n[t1, t2] (12–56 tok)", ha="center", va="center",
            fontsize=8.5, fontweight="bold", color="#B45309")

    # Post-rewind clean branch [76..98]
    ax.add_patch(FancyBboxPatch((77, 5.55), 21, 1.55, boxstyle="round,pad=0.1,rounding_size=0.25",
                                facecolor="#DCFCE7", edgecolor=GREEN, lw=1.6))
    ax.text(87.5, 6.32, "Clean Continuation\n(resumes KV at t0)", ha="center", va="center",
            fontsize=8.8, fontweight="bold", color=GREEN)

    # Markers t0, t1, t2
    for xpos, lbl, col in [(26.5, "t0\n(checkpoint)", BLUE), (56.5, "t1\n(strict_pre arms)", AMBER), (74.8, "t2\n(onset commits)", RED)]:
        ax.plot([xpos, xpos], [4.55, 7.35], color=col, lw=1.5, linestyle=":")
        ax.text(xpos, 4.35, lbl, ha="center", va="top", fontsize=8.3, fontweight="bold", color=col)

    # Rewind jump arrow (KV truncation — arches cleanly ABOVE boxes!)
    arr_kv = FancyArrowPatch((74.8, 7.22), (26.5, 7.22),
                             arrowstyle="-|>,head_length=6.5,head_width=3.8",
                             color=RED, lw=1.8, connectionstyle="arc3,rad=0.14")
    ax.add_patch(arr_kv)
    ax.text(50.5, 8.22, "KV hard-truncated to t0 (0 detour tokens kept in attention)",
            ha="center", va="center", fontsize=8.4, fontweight="bold", color=RED,
            bbox=dict(boxstyle="round,pad=0.18", fc=BG, ec="none"))

    # Bottom track: GDN Recurrent State Carryover (y = 1.0..2.5)
    ax.text(1.5, 3.05, "Recurrent GDN State (Norm-Preserved Residual Carryover)", fontsize=9.5, fontweight="bold", color=PURPLE)

    ax.add_patch(FancyBboxPatch((2, 1.15), 24, 1.4, boxstyle="round,pad=0.1,rounding_size=0.25",
                                facecolor="#F5F3FF", edgecolor=PURPLE, lw=1.4))
    ax.text(14, 1.85, "Snapshot S(t0)\n+ hard conv_state(t0)", ha="center", va="center", fontsize=8.5, fontweight="bold", color=PURPLE)

    ax.add_patch(FancyBboxPatch((54, 1.15), 20, 1.4, boxstyle="round,pad=0.1,rounding_size=0.25",
                                facecolor="#FEF3C7", edgecolor=AMBER, lw=1.4))
    ax.text(64, 1.85, "Capture S(t2)\n(holds error lesson)", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#B45309")

    ax.add_patch(FancyBboxPatch((77, 1.15), 21, 1.4, boxstyle="round,pad=0.1,rounding_size=0.25",
                                facecolor="#ECFDF5", edgecolor=TEAL, lw=1.6))
    ax.text(87.5, 1.85, "S_new = blend(S_t0, S_t2)\nscaled to ||S_t0||_F", ha="center", va="center", fontsize=8.4, fontweight="bold", color=TEAL)

    # Arrows connecting S(t0) -> S_new cleanly BELOW Capture S(t2), and S(t2) -> S_new straight
    ax.plot([14, 14, 87.5, 87.5], [1.05, 0.38, 0.38, 0.98], color=PURPLE, lw=1.6)
    _arrow(ax, 87.5, 0.55, 87.5, 1.08, color=PURPLE, lw=1.6)
    _arrow(ax, 74.1, 1.85, 76.9, 1.85, color=AMBER, lw=1.7)
    _arrow(ax, 87.5, 2.65, 87.5, 5.48, color=TEAL, lw=1.7, ls="--")

    fig.tight_layout(pad=0.35)
    fig.savefig(OUT_DIR / "rewind_crystallization_timeline.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    fig_architecture()
    fig_factorial_and_kv()
    fig_thermal_and_code()
    fig_rewind_timeline()
    print("Generated 4 figures in", OUT_DIR)
