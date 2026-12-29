#!/usr/bin/env python3
"""Generate Figure 5 (Temperature Replication, Five-Rule Trade-off, and Task Boundaries)
in v1.8.1 Editorial Publication Aesthetic (editorial_acl_nature).

100% real frozen CSV sources:
  - Panel (a): cross/fresh_pool.csv (4 fresh streams, T=0.60 vs T=1.00,
               before & after independent-pool redistribution, simultaneous 95% CIs)
  - Panel (b): figure_inputs/agreement.csv (5 rules across 10 QA settings,
               ΔV vs ΔJ trade-off matching Table 5)
  - Panel (c): figure_inputs/agreement.csv (ΔJ with simultaneous 95% CIs
               across QA Chat, QA Mix, BoolQ, and GSM8K across all 5 models)
"""
from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache_topic10_v181")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

EDIT_DIR = Path(__file__).resolve().parent
DELIVERY_DIR = EDIT_DIR.parent
RUN_ROOT = DELIVERY_DIR.parent
FIG_DIR = DELIVERY_DIR / "tex/figures"
PREV_DIR = RUN_ROOT / "work/figure_previews"
DATA_V12 = Path(os.environ.get("DATA_DIR", "./data")).resolve()

# Unified v1.8.1 Editorial Palette (editorial_acl_nature)
INK = "#1F2937"
MUTED = "#52606D"
SPINE = "#64748B"
BAND = "#F5F7FA"
GRID = "#DCE3EC"

TEAL = "#1D6F72"
STEEL = "#355C7D"
BURG = "#A63A4B"
OCHRE = "#B07D3A"
PLUM = "#6B5B95"

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "font.size": 8.0,
    "axes.titlesize": 8.3,
    "axes.titleweight": "bold",
    "axes.labelsize": 7.8,
    "axes.edgecolor": SPINE,
    "axes.linewidth": 0.75,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "text.color": INK,
    "axes.labelcolor": INK,
    "xtick.color": MUTED,
    "ytick.color": INK,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "legend.frameon": False,
    "legend.fontsize": 6.9,
})

MODELS = [
    ("q8", "Qwen3-8B"),
    ("q14", "Qwen3-14B"),
    ("l31", "Llama-3.1-8B"),
    ("rl", "Tülu 3 8B"),
    ("ol", "OLMo-2-1B"),
]
SHORT_MODELS = [
    ("q8", "Qwen3-8B"),
    ("q14", "Qwen3-14B"),
    ("l31", "Llama-3.1"),
    ("rl", "Tülu 3"),
    ("ol", "OLMo-2"),
]
STARTS = ["Mix", "Chat"]


def make_fig5():
    fp = pd.read_csv(DATA_V12 / "cross/fresh_pool.csv").set_index(["stream", "model", "start", "metric"]).sort_index()
    ag = pd.read_csv(DATA_V12 / "figure_inputs/agreement.csv")

    fig = plt.figure(figsize=(7.05, 3.18), facecolor="white")
    ax1 = fig.add_axes([0.165, 0.275, 0.262, 0.605])
    ax2 = fig.add_axes([0.494, 0.275, 0.214, 0.605])
    ax3 = fig.add_axes([0.794, 0.275, 0.194, 0.605])

    # =========================================================================
    # Panel (a): Two-Temperature Fresh-Stream Replication (T=0.60 vs T=1.00)
    # =========================================================================
    ys, labels, bands = [], [], []
    y = 0.0
    for mi, (mc, mname) in enumerate(MODELS):
        y0 = y
        for pi, st in enumerate(STARTS):
            ys.append(y)
            labels.append(f"{mname}  {st}" if pi == 0 else st)
            y += 1.0
        bands.append((y0 - 0.48, y - 1.0 + 0.48, mi))
        y += 0.35

    for y0, y1, mi in bands:
        if mi % 2 == 0:
            ax1.axhspan(y0, y1, color=BAND, zorder=0)
    ax1.axvline(0.0, color=MUTED, lw=0.8, ls="--", zorder=2)
    ax1.grid(axis="x", color=GRID, lw=0.55, ls="--", zorder=1)
    ax1.spines["left"].set_visible(False)
    ax1.tick_params(axis="y", length=0)
    ax1.set_ylim(ys[-1] + 0.65, ys[0] - 0.65)

    idx = 0
    for mc, _ in MODELS:
        for st in STARTS:
            y = ys[idx]
            for stream, shift, col, mk in [("low", -0.19, BURG, "o"), ("high", 0.19, OCHRE, "D")]:
                bef = fp.loc[(stream, mc, st, "before")]
                aft = fp.loc[(stream, mc, st, "after")]
                ax1.plot([float(aft.pp), float(bef.pp)], [y + shift, y + shift], color=col, lw=1.15, alpha=0.65, zorder=3)
                ax1.errorbar(
                    float(bef.pp), y + shift,
                    xerr=[[float(bef.pp - bef.lo)], [float(bef.hi - bef.pp)]],
                    fmt=mk, color=col, ms=4.3 if mk == "o" else 3.9,
                    elinewidth=1.05, capsize=1.6, mec="white", mew=0.4, zorder=6,
                )
                ax1.plot(
                    float(aft.pp), y + shift, marker=mk, mfc="white", mec=col,
                    ms=3.6 if mk == "o" else 3.3, mew=1.1, zorder=5,
                )
            idx += 1

    ax1.set_yticks(ys)
    ax1.set_yticklabels(labels, fontsize=7.0)
    ax1.set_xlim(-0.3, 10.8)
    ax1.set_xticks([0, 2, 4, 6, 8, 10])
    ax1.set_xlabel(r"Fresh-stream $\Delta J$ (pp)", labelpad=4)
    ax1.set_title("(a) Fresh Draws (T=0.6 vs. 1.0)", pad=9)
    ax1.text(10.6, ys[0] - 0.60, "20/20 > 0", ha="right", va="bottom", fontsize=6.8, color=BURG, fontweight="bold")

    # =========================================================================
    # Panel (b): Five Coordinated Rules Trade-off (ΔV vs ΔJ, 8-run QA, Table 5)
    # =========================================================================
    rsub = ag[
        (ag.panel.isin(["b8", "c8"]))
        & (ag.arm.isin(["ArQuota", "LatQuota", "StrQuota", "Sorted", "G10"]))
        & (ag.endpoint.isin(["vote", "wrong"]))
    ]
    rule_meta = [
        ("G10", "Prefix-ID", TEAL, "o", (6.15, 0.376, "left", "top")),
        ("Sorted", "Prefix-Sorted", STEEL, "s", (5.80, 0.454, "left", "bottom")),
        ("ArQuota", "Arithmetic", PLUM, "^", (7.18, 0.384, "left", "top")),
        ("StrQuota", "Stratified", OCHRE, "D", (7.16, 0.478, "center", "bottom")),
        ("LatQuota", "Lattice", BURG, "P", (8.60, 0.436, "right", "top")),
    ]

    ax2.grid(True, color=GRID, lw=0.55, ls="--", zorder=1)
    xs_r, ys_r = [], []
    for arm, rlbl, col, mk, (lx, ly, ha, va) in rule_meta:
        sub = rsub[rsub.arm == arm]
        v_all = float(sub[sub.endpoint == "vote"]["estimate"].mean()) * 100.0
        j_all = float(sub[sub.endpoint == "wrong"]["estimate"].mean()) * 100.0
        xs_r.append(j_all)
        ys_r.append(v_all)
        ax2.plot(j_all, v_all, marker=mk, mfc=col, mec="white", ms=7.8, mew=0.85, zorder=6)
        ax2.annotate(
            "Prefix-\nSorted" if rlbl == "Prefix-Sorted" else rlbl,
            xy=(j_all, v_all), xytext=(lx, ly),
            fontsize=6.7, color=col, fontweight="bold", ha=ha, va=va, linespacing=1.05,
            arrowprops=dict(arrowstyle="-", color=col, lw=0.8, alpha=0.85, shrinkA=1, shrinkB=5),
            zorder=7,
        )

    ax2.annotate(
        "", xy=(min(xs_r), 0.500), xytext=(max(xs_r), 0.500),
        arrowprops=dict(arrowstyle="<->", color=INK, lw=0.95),
    )
    ax2.text(
        (min(xs_r) + max(xs_r)) / 2.0, 0.505, "2.49 pp span",
        ha="center", va="bottom", fontsize=6.5, color=INK, fontweight="bold",
    )
    ax2.text(
        5.82, 0.357, "ΔV span: 0.07 pp",
        ha="left", va="bottom", fontsize=6.3, color=MUTED, style="italic",
    )

    ax2.set_xlim(5.65, 9.25)
    ax2.set_ylim(0.35, 0.525)
    ax2.set_xticks([6, 7, 8, 9])
    ax2.set_yticks([0.36, 0.40, 0.44, 0.48, 0.52])
    ax2.set_xlabel(r"Repeated wrong $\Delta J$ (pp)", labelpad=4)
    ax2.set_ylabel(r"Voting accuracy $\Delta V$ (pp)", labelpad=2)
    ax2.set_title("(b) Five Rules (Table 5)", pad=9)

    # =========================================================================
    # Panel (c): Task Boundary Profile (QA Chat, QA Mix, BoolQ, GSM8K)
    # =========================================================================
    task_specs = [
        ("c8", "QA Chat", BURG, "o", -0.24),
        ("b8", "QA Mix", PLUM, "s", -0.08),
        ("bool", "BoolQ", OCHRE, "D", 0.08),
        ("gsm", "GSM8K", TEAL, "^", 0.24),
    ]
    ym = np.arange(len(SHORT_MODELS), dtype=float)
    for mi in range(len(SHORT_MODELS)):
        if mi % 2 == 0:
            ax3.axhspan(mi - 0.45, mi + 0.45, color=BAND, zorder=0)
    ax3.axvline(0.0, color=MUTED, lw=0.85, ls="--", zorder=2)
    ax3.grid(axis="x", color=GRID, lw=0.55, ls="--", zorder=1)
    ax3.spines["left"].set_visible(False)
    ax3.tick_params(axis="y", length=0)
    ax3.set_ylim(len(SHORT_MODELS) - 0.55, -0.55)

    ag_idx = ag[(ag.arm == "mean") & (ag.endpoint == "wrong")].set_index(["model", "panel"])
    for mi, (mc, _) in enumerate(SHORT_MODELS):
        for pcode, plbl, col, mk, shf in task_specs:
            r = ag_idx.loc[(mc, pcode)]
            est = float(r.estimate) * 100.0
            lo = float(r.joint_lo) * 100.0
            hi = float(r.joint_hi) * 100.0
            ax3.errorbar(
                est, mi + shf, xerr=[[est - lo], [hi - est]],
                fmt=mk, color=col, ms=4.5 if mk != "D" else 4.0,
                elinewidth=1.1, capsize=1.6, mec="white", mew=0.4, zorder=5,
            )

    ax3.set_yticks(ym)
    ax3.set_yticklabels([lbl for _, lbl in SHORT_MODELS], fontsize=7.1)
    ax3.set_xlim(-1.4, 10.8)
    ax3.set_xticks([0, 3, 6, 9])
    ax3.set_xlabel(r"Repeated wrong $\Delta J$ (pp)", labelpad=4)
    ax3.set_title("(c) Task Boundaries", pad=9)
    ax3.text(10.6, -0.56, "GSM8K: 5/5 span 0", ha="right", va="bottom", fontsize=6.6, color=TEAL, fontweight="bold")

    # =========================================================================
    # Clean Aligned Frameless Editorial Bottom Legends
    # =========================================================================
    handles_a = [
        Line2D([0], [0], marker="o", color=BURG, mfc=BURG, mec="white", ms=5.2, lw=0, label=r"$T{=}0.60$ before"),
        Line2D([0], [0], marker="o", color=BURG, mfc="white", mec=BURG, ms=4.7, lw=0, label=r"$T{=}0.60$ sep. pool"),
        Line2D([0], [0], marker="D", color=OCHRE, mfc=OCHRE, mec="white", ms=4.8, lw=0, label=r"$T{=}1.00$ before"),
        Line2D([0], [0], marker="D", color=OCHRE, mfc="white", mec=OCHRE, ms=4.4, lw=0, label=r"$T{=}1.00$ sep. pool"),
    ]
    handles_b = [
        Line2D([0], [0], marker=mk, color=col, mfc=col, mec="white", ms=5.6, lw=0, label=rlbl)
        for _, rlbl, col, mk, _ in rule_meta
    ]
    handles_c = [
        Line2D([0], [0], marker=mk, color=col, mfc=col, mec="white", ms=5.2, lw=0, label=lbl)
        for _, lbl, col, mk, _ in task_specs
    ]

    fig.legend(
        handles=handles_a, loc="center", bbox_to_anchor=(0.235, 0.062),
        ncol=2, columnspacing=0.8, handlelength=1.0, handletextpad=0.35, labelspacing=0.22,
    )
    fig.legend(
        handles=handles_b, loc="center", bbox_to_anchor=(0.595, 0.062),
        ncol=2, columnspacing=0.75, handlelength=1.0, handletextpad=0.3, labelspacing=0.20,
    )
    fig.legend(
        handles=handles_c, loc="center", bbox_to_anchor=(0.875, 0.062),
        ncol=2, columnspacing=0.75, handlelength=1.0, handletextpad=0.35, labelspacing=0.22,
    )

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    PREV_DIR.mkdir(parents=True, exist_ok=True)
    pdf_out = FIG_DIR / "fig5-rules-boundaries.pdf"
    svg_out = EDIT_DIR / "fig5-rules-boundaries.svg"
    png_out = PREV_DIR / "fig5-rules-boundaries.png"
    fig.savefig(pdf_out, format="pdf", bbox_inches="tight", pad_inches=0.04, metadata={"CreationDate": None, "Creator": None})
    fig.savefig(svg_out, format="svg", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(png_out, format="png", dpi=200, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"Saved {pdf_out}, {svg_out}, {png_out}")


if __name__ == "__main__":
    make_fig5()
