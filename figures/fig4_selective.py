#!/usr/bin/env python3
"""Generate Figure 4 (Selective QA Risk-Coverage, Agreement Selection, Gate Cost & Interaction)
in v1.8.1 Editorial Publication Aesthetic (editorial_acl_nature).

100% real frozen CSV sources:
  - figure_inputs/agreement.csv
  - figure_inputs/union-rates.csv
  - figure_inputs/risk_coverage_grid.csv
  - figure_inputs/coverage_audit.csv
  - checks/selection_ci.csv
"""
from __future__ import annotations

import csv
import os
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_cache_topic10_v181")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import ConnectionPatch, Patch, Rectangle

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
SLATE = "#94A3B8"
BAND = "#F5F7FA"
GRID = "#DCE3EC"

TEAL = "#1D6F72"
TEAL_SOFT = "#63A3A5"
STEEL = "#355C7D"
STEEL_SOFT = "#82A3BE"
BURG = "#A63A4B"
BURG_FILL = "#F6DFE2"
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


def load_inputs():
    ag = defaultdict(dict)
    with (DATA_V12 / "figure_inputs/agreement.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["panel"] in ("b8", "c8") and r["arm"] in ("IID", "mean"):
                ag[(r["model"], r["panel"], r["arm"])][r["endpoint"]] = (
                    float(r["absolute"]) * 100.0,
                    float(r["estimate"]) * 100.0,
                )
    urates = {}
    with (DATA_V12 / "figure_inputs/union-rates.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["panel"] in ("b8", "c8") and r["arm"] in ("IID", "mean"):
                urates[(r["model"], r["panel"], r["rate"], r["arm"])] = {
                    "pooled": float(r["pooled"]) * 100.0,
                    "agreed": float(r["agreed"]) * 100.0,
                }
    rc_grid = pd.read_csv(DATA_V12 / "figure_inputs/risk_coverage_grid.csv")
    cov_audit = pd.read_csv(DATA_V12 / "figure_inputs/coverage_audit.csv")
    sel_ci = pd.read_csv(DATA_V12 / "checks/selection_ci.csv")
    return ag, urates, rc_grid, cov_audit, sel_ci


def make_fig4():
    ag, urates, rc_grid, cov_audit, sel_ci = load_inputs()
    ys, labels, bands = row_positions()

    fig = plt.figure(figsize=(7.05, 3.28), facecolor="white")
    ax1 = fig.add_axes([0.072, 0.270, 0.285, 0.625])
    ax2 = fig.add_axes([0.488, 0.270, 0.195, 0.625])
    ax3 = fig.add_axes([0.758, 0.625, 0.228, 0.270])
    ax4 = fig.add_axes([0.758, 0.270, 0.228, 0.258])

    # =========================================================================
    # Panel (a): Tülu 3 8B Chat Risk-Coverage Curves + Zoom Inset
    # =========================================================================
    grid = rc_grid[(rc_grid.model == "rl") & (rc_grid.panel == "c8")].sort_values("frac_of_common")
    assert np.allclose(grid[grid.frac_of_common == 0.5][["P0_pct", "P1_pct"]], [[74.46, 75.14]], atol=0.005)

    ax1.grid(True, color=GRID, lw=0.55, ls="--", zorder=0)
    curve_specs = [
        ("P0_pct", "-", STEEL, 1.5),
        ("A0_prec_pct", "--", STEEL_SOFT, 1.25),
        ("P1_pct", "-", TEAL, 1.75),
        ("A1_prec_pct", "--", TEAL_SOFT, 1.25),
    ]
    for k, ls, col, lw in curve_specs:
        ax1.plot(grid.coverage_pct, grid[k], ls, color=col, lw=lw, zorder=3)

    tulu_comm = ag[("rl", "c8", "IID")]["same"][0]        # 77.53%
    tulu_half = tulu_comm * 0.5                           # 38.77%
    tulu_iid_p = ag[("rl", "c8", "IID")]["precision"][0]  # 54.96%
    tulu_crd_r = ag[("rl", "c8", "mean")]["same"][0]      # 87.12%
    tulu_crd_p = ag[("rl", "c8", "mean")]["precision"][0] # 50.76%
    tulu_crd_pool = urates[("rl", "c8", "full", "mean")]["pooled"]  # 56.42%
    tulu_crd_agr = urates[("rl", "c8", "full", "mean")]["agreed"]   # 56.16%
    tulu_iid_pool = urates[("rl", "c8", "full", "IID")]["pooled"]   # 56.24%

    ax1.axvline(tulu_half, color=SLATE, lw=0.75, ls=":", zorder=1)
    ax1.axvline(tulu_comm, color=MUTED, lw=0.85, ls=":", zorder=1)
    ax1.text(tulu_half + 1.0, 83.2, "Half 38.8%", fontsize=6.1, color=MUTED, ha="left", va="top")
    ax1.text(tulu_comm + 1.1, 83.2, "Comm.\n77.5%", fontsize=6.1, color=INK, ha="left", va="top", fontweight="bold", linespacing=1.12)

    # Preserve Frozen Fig 4's At-Half pooling values cleanly in open upper-mid space!
    ax1.annotate(
        "At Half, pooling\nIID 74.46%\nCoord. 75.14%",
        xy=(tulu_half + 0.3, 75.14),
        xytext=(48.5, 76.2),
        fontsize=5.6, color=INK, ha="left", va="center", linespacing=1.18,
        bbox=dict(fc="white", ec="#CBD5E1", lw=0.55, pad=1.7, alpha=0.94),
        arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=0.75, mutation_scale=6),
    )

    # Operating markers
    ax1.plot(tulu_comm, tulu_iid_p, "o", color=STEEL, mfc="white", ms=4.8, mew=1.3, zorder=6)
    ax1.plot(tulu_comm, tulu_iid_pool, "^", color=STEEL, ms=5.3, mec="white", mew=0.4, zorder=6)
    ax1.plot(tulu_comm, tulu_crd_agr, "o", color=TEAL, mfc="white", ms=4.8, mew=1.3, zorder=6)
    ax1.plot(tulu_comm, tulu_crd_pool, "^", color=TEAL, ms=5.5, mec="white", mew=0.4, zorder=7)
    ax1.plot(tulu_crd_r, tulu_crd_p, "o", color=BURG, ms=5.8, mec="white", mew=0.55, zorder=8)

    ax1.annotate(
        "All coord.\n(−4.2 pp)",
        xy=(tulu_crd_r - 0.5, tulu_crd_p + 1.0),
        xytext=(81.5, 67.2),
        fontsize=6.3, color=BURG, ha="center", va="bottom", fontweight="bold",
        arrowprops=dict(arrowstyle="-|>", color=BURG, lw=0.9, mutation_scale=6.5),
    )

    # Zoom inset around Common showing BOTH +1.28 pp (IID) and +0.26 pp (Coord.)
    zoom_x0, zoom_x1 = 69.5, 79.2
    zoom_y0, zoom_y1 = 54.1, 60.0
    ax1.add_patch(Rectangle((zoom_x0, zoom_y0), zoom_x1 - zoom_x0, zoom_y1 - zoom_y0,
                            fc="none", ec=SPINE, lw=0.8, ls="-", zorder=5))

    ax_in = ax1.inset_axes([0.08, 0.11, 0.48, 0.36])
    ax_in.set_facecolor("#FFFFFF")
    ax_in.grid(True, color=GRID, lw=0.45, ls="--", zorder=0)
    for k, ls, col, lw in curve_specs:
        ax_in.plot(grid.coverage_pct, grid[k], ls, color=col, lw=lw * 0.92, zorder=3)
    ax_in.axvline(tulu_comm, color=MUTED, lw=0.7, ls=":", zorder=1)
    ax_in.plot(tulu_comm, tulu_iid_p, "o", color=STEEL, mfc="white", ms=4.2, mew=1.2, zorder=6)
    ax_in.plot(tulu_comm, tulu_iid_pool, "^", color=STEEL, ms=4.7, mec="white", mew=0.35, zorder=6)
    ax_in.plot(tulu_comm, tulu_crd_agr, "o", color=TEAL, mfc="white", ms=4.2, mew=1.2, zorder=6)
    ax_in.plot(tulu_comm, tulu_crd_pool, "^", color=TEAL, ms=4.9, mec="white", mew=0.35, zorder=7)

    # Both pooling gains clearly labeled in Zoom inset (zero curve crossing!)
    ax_in.annotate(
        "IID +1.28 pp", xy=(tulu_comm - 0.15, (tulu_iid_p + tulu_iid_pool) / 2),
        xytext=(72.8, 54.85), fontsize=5.6, color=STEEL, fontweight="bold", ha="center", va="center",
        arrowprops=dict(arrowstyle="-|>", color=STEEL, lw=0.75, mutation_scale=5.0),
    )
    ax_in.annotate(
        "Coord.\n+0.26 pp", xy=(tulu_comm, tulu_crd_pool + 0.12),
        xytext=(76.3, 58.35), fontsize=5.4, color=TEAL, fontweight="bold", ha="center", va="center", linespacing=1.1,
        arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=0.75, mutation_scale=5.0),
    )
    ax_in.text(78.9, 59.7, "Zoom", fontsize=5.6, color=MUTED, fontweight="bold", ha="right", va="top")

    ax_in.set_xlim(zoom_x0, zoom_x1)
    ax_in.set_ylim(zoom_y0, zoom_y1)
    ax_in.set_xticks([70, 77.5])
    ax_in.set_xticklabels(["70", "77.5"], fontsize=5.6)
    ax_in.set_yticks([55, 57, 59])
    ax_in.set_yticklabels(["55", "57", "59"], fontsize=5.6)
    ax_in.tick_params(length=2, pad=1.1)
    for sp in ax_in.spines.values():
        sp.set_visible(True)
        sp.set_color(SPINE)
        sp.set_linewidth(0.75)

    con = ConnectionPatch(
        xyA=(zoom_x0, zoom_y0), coordsA=ax1.transData,
        xyB=(1.0, 0.25), coordsB=ax_in.transAxes,
        color=SPINE, lw=0.7, ls=":",
    )
    ax1.add_artist(con)

    ax1.set_xlim(22, 92)
    ax1.set_ylim(47.0, 84.5)
    ax1.set_xticks([30, 50, 70, 90])
    ax1.set_yticks([50, 60, 70, 80])
    ax1.set_xlabel("Response rate (%)", labelpad=4)
    ax1.set_ylabel("Answered precision (%)", labelpad=2.5)
    ax1.set_title("(a) Tülu 3 Chat: Matched Rates", pad=8)

    # =========================================================================
    # Panel (b): 10-Setting Rate-Matched Selection (Bold Readable CIs)
    # =========================================================================
    for y0, y1, mi in bands:
        if mi % 2 == 0:
            ax2.axhspan(y0, y1, color=BAND, zorder=0)
    ax2.axvline(0.0, color=MUTED, lw=0.8, ls="--", zorder=2)
    ax2.grid(axis="x", color=GRID, lw=0.55, ls="--", zorder=1)
    ax2.spines["left"].set_visible(False)
    ax2.tick_params(axis="y", length=0)
    ax2.set_ylim(ys[-1] + 0.65, ys[0] - 0.65)

    d = sel_ci[sel_ci.stream == "qa"].set_index(["model", "panel", "metric"])
    points = [
        ("initial", BURG, "o", -0.23, 4.4),
        ("random_balanced", STEEL, "D", 0.23, 4.0),
        ("ranked", TEAL, "s", 0.0, 4.4),
    ]
    for i, (mc, _) in enumerate(MODELS):
        for j, (_, panel) in enumerate(PANELS):
            y = ys[2 * i + j]
            ax2.axhline(y, color="#E4EAF0", lw=0.5, zorder=1)
            for kind, col, mk, shift, ms in points:
                z = d.loc[mc, panel, kind]
                ax2.errorbar(
                    float(z.estimate), y + shift,
                    xerr=[[float(z.estimate - z.lo)], [float(z.hi - z.estimate)]],
                    fmt=mk, color=col, ms=ms, elinewidth=1.2, capsize=1.7,
                    capthick=0.9, mec="white", mew=0.45, zorder=5,
                )
    ax2.set_yticks(ys)
    ax2.set_yticklabels(labels, fontsize=7.0)
    ax2.set_xlim(-5.0, 3.0)
    ax2.set_xticks([-4, -2, 0, 2])
    ax2.set_xlabel("Precision vs. IID (pp)", labelpad=4)
    ax2.set_title("(b) Selecting agreements", pad=8)

    # =========================================================================
    # Panel (c): Signed Gate Cost C_0 vs C_1 (Sharp Rectangular Grouped Bars)
    # =========================================================================
    c0_df = cov_audit[cov_audit.metric == "iid_gate_cost"].sort_values("rate")
    c1_df = cov_audit[cov_audit.metric == "coord_gate_cost"].sort_values("rate")
    rates_pct = np.round(c0_df["rate"].values * 100.0).astype(int)
    x_idx = np.arange(len(rates_pct))
    bw = 0.37

    ax3.axhline(0.0, color=INK, lw=0.8, zorder=2)
    ax3.grid(axis="y", color=GRID, lw=0.55, ls="--", zorder=1)

    c0_vals = c0_df["value"].values
    c0_err = np.vstack([c0_vals - c0_df["sim_lo"].values, c0_df["sim_hi"].values - c0_vals])
    c1_vals = c1_df["value"].values
    c1_err = np.vstack([c1_vals - c1_df["sim_lo"].values, c1_df["sim_hi"].values - c1_vals])

    ax3.bar(
        x_idx - bw / 2, c0_vals, width=bw, color=STEEL,
        edgecolor="white", linewidth=0.45, yerr=c0_err, capsize=1.6,
        error_kw={"elinewidth": 0.85, "ecolor": INK, "capthick": 0.75}, zorder=3,
    )
    ax3.bar(
        x_idx + bw / 2, c1_vals, width=bw, color=PLUM,
        edgecolor="white", linewidth=0.45, yerr=c1_err, capsize=1.6,
        error_kw={"elinewidth": 0.85, "ecolor": INK, "capthick": 0.75}, zorder=3,
    )
    ax3.text(-0.42, -2.02, "↓ 16-pool better", fontsize=6.1, color=STEEL, style="italic", ha="left", va="bottom")
    ax3.text(5 - bw / 2 - 0.14, -1.80, "−1.64", fontsize=5.9, color=STEEL, fontweight="bold", ha="center", va="top")
    ax3.text(5.08, -0.72, "−0.53", fontsize=5.9, color=PLUM, fontweight="bold", ha="left", va="top")

    ax3.set_xlim(-0.55, 6.25)
    ax3.set_ylim(-2.22, 0.25)
    ax3.set_yticks([-2.0, -1.0, 0.0])
    ax3.set_xticks(x_idx)
    ax3.set_xticklabels([f"{r}%" for r in rates_pct], fontsize=6.5)
    ax3.tick_params(axis="x", labelbottom=False, length=2)
    ax3.set_ylabel(r"$C{=}G{-}P$ (pp)", labelpad=2, fontsize=7.2)
    ax3.set_title("(c) Gate Cost vs. Coverage", pad=8)

    # =========================================================================
    # Panel (d): Interaction Share (C_1 - C_0) / Delta G (Shaded 95% CI Band)
    # =========================================================================
    sh_df = cov_audit[cov_audit.metric == "percent"].sort_values("rate")
    xs = x_idx.astype(float)
    ys_val = sh_df["value"].values
    ys_lo = sh_df["sim_lo"].values
    ys_hi = sh_df["sim_hi"].values

    ax4.axhline(50.0, color=MUTED, lw=0.8, ls="--", zorder=2)
    ax4.grid(True, color=GRID, lw=0.55, ls="--", zorder=1)
    ax4.fill_between(xs, ys_lo, ys_hi, color=BURG_FILL, alpha=0.95, zorder=3)
    ax4.plot(xs, ys_val, "-o", color=BURG, lw=1.75, ms=4.2, mec="white", mew=0.5, zorder=5)

    ax4.text(0.10, 14.0, "7.7%", fontsize=6.3, color=BURG, fontweight="bold", ha="left", va="bottom")
    ax4.text(3.0, 31.5, "40.6%", fontsize=6.3, color=BURG, fontweight="bold", ha="center", va="top")
    ax4.text(4.0, 64.5, "57.7%", fontsize=6.3, color=BURG, fontweight="bold", ha="right", va="bottom")
    ax4.text(5.15, 76.2, "72.1%", fontsize=6.5, color=BURG, fontweight="bold", ha="right", va="bottom")
    ax4.text(0.0, 53.5, "50% share", fontsize=6.0, color=MUTED, style="italic", ha="left", va="bottom")

    ax4.set_xlim(-0.4, 5.4)
    ax4.set_ylim(0, 90)
    ax4.set_yticks([0, 25, 50, 75])
    ax4.set_yticklabels(["0%", "25%", "50%", "75%"], fontsize=6.8)
    ax4.set_xticks([0, 2, 5])
    ax4.set_xticklabels(["50%\n(32.5)", "70%\n(45.6)", "100%\n(65.1)"], fontsize=6.6)
    ax4.set_ylabel(r"$(C_1{-}C_0)/\Delta G$", labelpad=1.5, fontsize=7.0)
    ax4.set_xlabel("% of Common (mean cov., %)", labelpad=3.5, fontsize=7.2)
    ax4.set_title(r"(d) Interaction share of $\Delta G$", pad=4.5, fontsize=7.9)

    # =========================================================================
    # Clean Aligned Frameless Editorial Bottom Legends
    # =========================================================================
    handles_a = [
        Line2D([0], [0], color=TEAL, lw=1.7, label="Coord. 16-pool"),
        Line2D([0], [0], color=TEAL_SOFT, lw=1.25, ls="--", label="Coord. 2×8"),
        Line2D([0], [0], color=STEEL, lw=1.5, label="IID 16-pool"),
        Line2D([0], [0], color=STEEL_SOFT, lw=1.25, ls="--", label="IID 2×8"),
    ]
    handles_b = [
        Line2D([0], [0], marker="o", color=BURG, ms=4.8, lw=0, label="All agreements"),
        Line2D([0], [0], marker="D", color=STEEL, ms=4.4, lw=0, label="Random at Common"),
        Line2D([0], [0], marker="s", color=TEAL, ms=4.8, lw=0, label="Ranked at Common"),
    ]
    handles_cd = [
        Patch(fc=STEEL, ec="none", label=r"IID gate cost ($C_0$)"),
        Patch(fc=PLUM, ec="none", label=r"Coord. gate cost ($C_1$)"),
        Line2D([0], [0], marker="o", color=BURG, ms=4.4, lw=1.5, label="Cost share (95% CI)"),
    ]

    fig.legend(
        handles=handles_a, loc="center", bbox_to_anchor=(0.205, 0.058),
        ncol=2, columnspacing=0.9, handlelength=1.4, handletextpad=0.4, labelspacing=0.25,
    )
    fig.legend(
        handles=handles_b, loc="center", bbox_to_anchor=(0.558, 0.058),
        ncol=1, handlelength=1.1, handletextpad=0.4, labelspacing=0.22,
    )
    fig.legend(
        handles=handles_cd, loc="center", bbox_to_anchor=(0.868, 0.058),
        ncol=1, handlelength=1.25, handletextpad=0.4, labelspacing=0.22,
    )

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    PREV_DIR.mkdir(parents=True, exist_ok=True)
    pdf_out = FIG_DIR / "fig4-selective.pdf"
    svg_out = EDIT_DIR / "fig4-selective.svg"
    png_out = PREV_DIR / "fig4-selective.png"
    fig.savefig(pdf_out, format="pdf", bbox_inches="tight", pad_inches=0.04, metadata={"CreationDate": None, "Creator": None})
    fig.savefig(svg_out, format="svg", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(png_out, format="png", dpi=200, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"Saved {pdf_out}, {svg_out}, {png_out}")


if __name__ == "__main__":
    make_fig4()
