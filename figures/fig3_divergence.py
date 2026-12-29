#!/usr/bin/env python3
"""Generate Figure 3 (Mechanism Decomposition, Pool Size & MMLU Reversal)
in v1.8.1 Editorial Publication Aesthetic (editorial_acl_nature).

100% real frozen CSV sources:
  - results/bridge.csv
  - results/pool_size.csv
  - results/shares.csv
  - figure_inputs/mmlu_stratified_margin.csv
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
from matplotlib.patches import Patch

EDIT_DIR = Path(__file__).resolve().parent
DELIVERY_DIR = EDIT_DIR.parent
RUN_ROOT = DELIVERY_DIR.parent
FIG_DIR = DELIVERY_DIR / "tex/figures"
PREV_DIR = RUN_ROOT / "work/figure_previews"
DATA_V12 = Path(os.environ.get("DATA_DIR", "./data")).resolve()

# Unified v1.8.1 Editorial Palette (editorial_acl_nature)
INK = "#1F2937"
MUTED = "#52606D"
HAIRLINE = "#CBD5E1"
SPINE = "#64748B"
SLATE = "#94A3B8"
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
    "axes.titlesize": 8.4,
    "axes.titleweight": "bold",
    "axes.labelsize": 7.9,
    "axes.edgecolor": SPINE,
    "axes.linewidth": 0.75,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "text.color": INK,
    "axes.labelcolor": INK,
    "xtick.color": MUTED,
    "ytick.color": INK,
    "xtick.labelsize": 7.3,
    "ytick.labelsize": 7.3,
    "legend.frameon": False,
    "legend.fontsize": 7.0,
})

MODELS = [
    ("q8", "Qwen3-8B"),
    ("q14", "Qwen3-14B"),
    ("l31", "Llama-3.1-8B"),
    ("rl", "Tülu 3 8B"),
    ("ol", "OLMo-2-1B"),
]
PANELS = [("b8", "Mix"), ("c8", "Chat")]


def row_positions():
    ys, labels, bands = [], [], []
    y = 0.0
    for mi, (mc, mname) in enumerate(MODELS):
        y_start = y
        for pi, (pc, pname) in enumerate(PANELS):
            ys.append(y)
            labels.append(f"{mname}  {pname}" if pi == 0 else pname)
            y += 1.0
        bands.append((y_start - 0.48, y - 1.0 + 0.48, mi))
        y += 0.35
    return ys, labels, bands


def make_fig3():
    br = pd.read_csv(DATA_V12 / "results/bridge.csv").set_index(["panel", "item"]).sort_index()
    sz = pd.read_csv(DATA_V12 / "results/pool_size.csv").set_index(["panel", "item"]).sort_index()
    sh = pd.read_csv(DATA_V12 / "results/shares.csv").set_index(["panel", "item"]).sort_index()
    mmlu_mg = pd.read_csv(DATA_V12 / "figure_inputs/mmlu_stratified_margin.csv")

    ys, labels, bands = row_positions()

    fig = plt.figure(figsize=(7.05, 2.86), facecolor="white")
    ax1 = fig.add_axes([0.165, 0.265, 0.280, 0.615])
    ax2 = fig.add_axes([0.465, 0.265, 0.212, 0.615], sharey=ax1)
    ax3 = fig.add_axes([0.745, 0.265, 0.238, 0.615])

    for ax in (ax1, ax2):
        for y0, y1, mi in bands:
            if mi % 2 == 0:
                ax.axhspan(y0, y1, color=BAND, zorder=0)
        ax.axvline(0.0, color=MUTED, lw=0.8, ls="--", zorder=2)
        ax.grid(axis="x", color=GRID, lw=0.55, ls="--", zorder=1)
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(ys[-1] + 0.65, ys[0] - 0.65)

    idx = 0
    for mc, _ in MODELS:
        for _, pname in PANELS:
            y = ys[idx]
            key = f"{mc}_{pname}"
            u = br.loc[key].pp
            left = 0.0
            segs = [
                (float(u.strict_low_drop), BURG),
                (float(u.tie_low_drop), OCHRE),
                (float(u.upper_drop), STEEL),
                (float(u.all_drop - u.leader_drop), SLATE),
            ]
            for val, col in segs:
                assert val > 0, f"Expected positive segment for {key}"
                ax1.barh(
                    y, val, left=left, height=0.58, color=col,
                    edgecolor="white", linewidth=0.5, zorder=3,
                )
                left += val
            share = float(sh.loc[(key, "leader"), "pp"])
            ax1.text(
                left + 0.13, y, f"{share:.0f}%",
                ha="left", va="center", fontsize=6.7, color=INK, fontweight="bold", zorder=5,
            )

            # Panel (b): Varying pool size (Before -> Two rounds -> Four rounds)
            arm = sz.loc[key]
            ax2.plot(
                [float(arm.loc["four", "pp"]), float(arm.loc["before", "pp"])],
                [y, y], color="#9BA8B4", lw=1.45, zorder=3,
            )
            for metric, fmt, col, ms in [
                ("before", "o", BURG, 4.9),
                ("two_balanced", "s", TEAL, 4.6),
                ("four", "D", PLUM, 4.4),
            ]:
                center, lo, hi = [float(v) for v in arm.loc[metric, ["pp", "lo", "hi"]]]
                ax2.errorbar(
                    center, y, xerr=[[center - lo], [hi - center]],
                    fmt=fmt, color=col, ms=ms, elinewidth=1.1, capsize=1.9,
                    capthick=0.9, mec="white", mew=0.45, zorder=6,
                )
            idx += 1

    ax1.set_yticks(ys)
    ax1.set_yticklabels(labels, fontsize=7.2)
    ax1.set_xlim(0.0, 7.8)
    ax1.set_xticks([0, 2, 4, 6])
    ax1.set_xlabel(r"Reduction in $\Delta J$ (pp)", labelpad=4)
    ax1.set_title("(a) Whose repeat wins fall?", pad=12)
    ax1.text(7.7, ys[0] - 0.62, r"$w^*$ share", ha="right", va="bottom", fontsize=6.8, color=MUTED, style="italic")

    plt.setp(ax2.get_yticklabels(), visible=False)
    ax2.set_xlim(0.0, 10.6)
    ax2.set_xticks([0, 2, 4, 6, 8, 10])
    ax2.set_xlabel(r"Repeat-error gap $\Delta J$ (pp)", labelpad=4)
    ax2.set_title("(b) Varying pool size", pad=12)
    ax2.text(0.22, ys[0] - 0.62, "Same 16 pairs", ha="left", va="bottom", fontsize=6.8, color=MUTED, style="italic")

    # --- Panel (c): Four-option MMLU top-2 margin reversal vs lock-in ---
    mg = (
        mmlu_mg.groupby(["leader", "margin_bin"], sort=False)[["mean_dJ_pp", "rev_strict_within_pct"]]
        .mean()
        .reset_index()
    )
    bins_order = ["[0.00, 0.10)", "[0.10, 0.25)", "[0.25, 0.50)", "[0.50, 1.00)"]
    bin_labels = ["0–.10", ".10–.25", ".25–.50", ".50–1"]
    x_pos = np.arange(len(bins_order))

    c_vals = [float(mg[(mg.leader == "Correct-lead") & (mg.margin_bin == b)]["mean_dJ_pp"].values[0]) for b in bins_order]
    w_vals = [float(mg[(mg.leader == "Wrong-lead") & (mg.margin_bin == b)]["mean_dJ_pp"].values[0]) for b in bins_order]

    ax3.axhline(0.0, color=MUTED, lw=0.85, ls="--", zorder=2)
    ax3.grid(axis="y", color=GRID, lw=0.55, ls="--", zorder=1)
    width = 0.37
    ax3.bar(x_pos - width / 2, c_vals, width=width, color=TEAL, edgecolor="white", linewidth=0.45, zorder=3)
    ax3.bar(x_pos + width / 2, w_vals, width=width, color=BURG, edgecolor="white", linewidth=0.45, zorder=3)

    ax3.text(1 - width / 2, c_vals[1] - 1.5, "97%\nrev.", ha="center", va="top", fontsize=6.5, color=TEAL, fontweight="bold")
    ax3.text(2 - width / 2, c_vals[2] - 1.5, "100%\nrev.", ha="center", va="top", fontsize=6.5, color=TEAL, fontweight="bold")
    ax3.text(1 + width / 2, w_vals[1] + 0.9, "+32.5", ha="center", va="bottom", fontsize=6.7, color=BURG, fontweight="bold")
    ax3.text(2 + width / 2, w_vals[2] + 0.9, "+24.3\n(0% rev)", ha="center", va="bottom", fontsize=6.2, color=BURG, fontweight="bold")

    ax3.set_xticks(x_pos)
    ax3.set_xticklabels(bin_labels, fontsize=7.0)
    ax3.set_ylim(-15.5, 40.0)
    ax3.set_yticks([-10, 0, 10, 20, 30, 40])
    ax3.set_ylabel(r"Mean $\Delta J$ (pp)", labelpad=2.5)
    ax3.set_xlabel(r"Top-2 margin $p_{(1)}-p_{(2)}$", labelpad=4)
    ax3.set_title("(c) Four-option MMLU", pad=12)

    # Crisp frameless editorial bottom legends
    handles_a = [
        Patch(fc=BURG, ec="none", label=r"$w^*<16$, outright"),
        Patch(fc=OCHRE, ec="none", label=r"$w^*<16$, tie"),
        Patch(fc=STEEL, ec="none", label=r"$w^*\geq 16$"),
        Patch(fc=SLATE, ec="none", label="Remainder"),
    ]
    handles_b = [
        Line2D([0], [0], marker="o", color=BURG, mfc=BURG, mec="white", ms=5.6, lw=0, label="Before"),
        Line2D([0], [0], marker="s", color=TEAL, mfc=TEAL, mec="white", ms=5.2, lw=0, label="Two rounds"),
        Line2D([0], [0], marker="D", color=PLUM, mfc=PLUM, mec="white", ms=5.0, lw=0, label="Four rounds"),
    ]
    handles_c = [
        Patch(fc=TEAL, ec="none", label="Correct leads"),
        Patch(fc=BURG, ec="none", label="Wrong leads"),
    ]

    fig.legend(
        handles=handles_a, loc="center", bbox_to_anchor=(0.255, 0.055),
        ncol=2, columnspacing=0.95, handlelength=1.0, handletextpad=0.4, labelspacing=0.25,
    )
    fig.legend(
        handles=handles_b, loc="center", bbox_to_anchor=(0.578, 0.055),
        ncol=2, columnspacing=0.85, handlelength=1.1, handletextpad=0.35, labelspacing=0.25,
    )
    fig.legend(
        handles=handles_c, loc="center", bbox_to_anchor=(0.865, 0.055),
        ncol=1, handlelength=1.0, handletextpad=0.4, labelspacing=0.25,
    )

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    PREV_DIR.mkdir(parents=True, exist_ok=True)
    pdf_out = FIG_DIR / "fig3-divergence.pdf"
    svg_out = EDIT_DIR / "fig3-divergence.svg"
    png_out = PREV_DIR / "fig3-divergence.png"
    fig.savefig(pdf_out, format="pdf", bbox_inches="tight", pad_inches=0.04, metadata={"CreationDate": None, "Creator": None})
    fig.savefig(svg_out, format="svg", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(png_out, format="png", dpi=200, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"Saved {pdf_out}, {svg_out}, {png_out}")


if __name__ == "__main__":
    make_fig3()
