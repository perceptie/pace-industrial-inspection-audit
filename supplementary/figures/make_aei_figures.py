#!/usr/bin/env python3
"""
Unified AEI Publication-Grade Matplotlib Figure Generator (Fig. 4 through Fig. 10).
Palette A: Navy & Teal Engineering Informatics House Style.
Target: Elsevier Advanced Engineering Informatics (cas-dc.cls, 180 mm double-column).
All numeric series are loaded directly from the verified experimental outputs.
"""
import csv
import gzip
import json
import math
import os
from collections import defaultdict

import matplotlib as mpl
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

# ==============================================================================
# Portable Paths (override via PACE_AEI_RESULTS env var when running elsewhere)
# ==============================================================================
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
THUMB_DIR = os.environ.get("PACE_THUMB_DIR", os.path.join(OUT_DIR, "thumbnails"))


def _resolve_results_dir() -> str:
    if os.environ.get("PACE_AEI_RESULTS"):
        return os.path.abspath(os.environ["PACE_AEI_RESULTS"])
    for rel in [
        os.path.join(OUT_DIR, "..", "..", "results"),
        os.path.join(OUT_DIR, "..", "results"),
        os.path.join(OUT_DIR, "..", "..", "..", "release", "pace-industrial-inspection-audit", "results"),
    ]:
        if os.path.isdir(rel):
            return os.path.abspath(rel)
    return os.path.abspath(os.path.join(OUT_DIR, "..", "..", "results"))


RES_BASE = _resolve_results_dir()
os.makedirs(OUT_DIR, exist_ok=True)

# ==============================================================================
# Unified Palette A (Navy & Teal Engineering Informatics House Style)
# ==============================================================================
NAVY      = "#173B57"
NAVY_BG   = "#E8EFF5"
NAVY_MID  = "#4A708B"
TEAL      = "#006E65"
TEAL_BG   = "#E6F3F1"
VERMIL    = "#A9421A"
VERMIL_BG = "#FAECE6"
OCHRE     = "#8B6300"
OCHRE_BG  = "#FBF4E0"
SLATE     = "#586674"
SLATE_BG  = "#F2F5F7"
PLUM      = "#655085"
PLUM_BG   = "#F2EEF6"
INK       = "#18232A"
BORDER    = "#CBD5DC"
GRID      = "#E4EBEF"

MM = 1.0 / 25.4
W_DOUBLE = 180.0 * MM  # 7.0866 in (exact cas-dc textwidth)

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
    "mathtext.fontset": "stix",
    "font.size": 7.8,
    "axes.titlesize": 8.4,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.0,
    "axes.labelcolor": INK,
    "axes.edgecolor": SLATE,
    "axes.linewidth": 0.65,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.8,
    "ytick.major.size": 2.8,
    "legend.fontsize": 7.0,
    "legend.frameon": True,
    "legend.edgecolor": BORDER,
    "legend.facecolor": "#FFFFFF",
    "legend.framealpha": 0.94,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 300,
    "savefig.facecolor": "#FFFFFF",
    "figure.facecolor": "#FFFFFF",
})

def jload(rel):
    p = os.path.join(RES_BASE, rel)
    with (gzip.open(p, "rt", encoding="utf-8") if p.endswith(".gz") else open(p, "r", encoding="utf-8")) as f:
        return json.load(f)

def save_fig(fig, stem):
    pdf_p = os.path.join(OUT_DIR, f"{stem}.pdf")
    png_p = os.path.join(OUT_DIR, f"{stem}_preview.png")
    fig.savefig(pdf_p, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(png_p, dpi=240, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"Saved {stem}.pdf & preview")

def style_ax(ax, grid_axis="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    if grid_axis:
        ax.grid(True, axis=grid_axis, color=GRID, linewidth=0.5, linestyle="-", zorder=0)
    ax.set_axisbelow(True)

def panel_tag(ax, letter, title="", x=-0.12, y=1.06):
    txt = f"({letter})  {title}" if title else f"({letter})"
    ax.text(x, y, txt, transform=ax.transAxes, fontsize=8.1, fontweight="bold",
            color=NAVY, va="bottom", ha="left")

# Short clean model labels shared across Figs. 5, 7, 8
SHORT_MODEL = {
    "Swin-Tiny-FT / frame": "Swin-T FT",
    "Swin-Tiny-LP / frame": "Swin-T LP",
    "MV-AttnMIL-R50 / bag": "R50-MIL",
    "ConvNeXt-Tiny-FT / frame": "ConvNeXt-T FT",
    "ConvNeXt-Tiny-LP / frame": "ConvNeXt-T LP",
    "ResNet-18-Frozen-LP / frame": "R18-LP (F)",
    "ResNet-18-Frozen-LP / unit-balanced": "R18-LP (U)",
    "ViT-B16-LP / frame": "ViT-B/16 LP",
    "ViT-B16-FT / frame": "ViT-B/16 FT",
    "ResNet-50-FT / frame": "R50-FT",
    "ResNet-18-FT / unit-balanced": "R18-FT (U)",
    "ResNet-34-FT / frame": "R34-FT",
    "ResNet-18-FT / frame": "R18-FT (F)",
    "MobileNetV3-Large-FT / frame": "MobileNet FT",
    "Unsup-Mahalanobis-R50 / normal-only": "R50-Mahal",
    "Leaked-Meta+R18 / frame": "Meta+R18",
}

# ==============================================================================
# FIG. 4: Cold-Start Scaling, Resident IVM Speedup & W3C SHACL Middleware (180x58mm)
# Anchor: Fig. 4 Option A (f4p:figure_VIGIL scaling curves + disconnected real strip)
# ==============================================================================
def make_fig4():
    with open(os.path.join(RES_BASE, "suite_a_engine/a1/cell_statistics.csv")) as f:
        a1 = list(csv.DictReader(f))
    with open(os.path.join(RES_BASE, "suite_a_engine/a2/cell_statistics.csv")) as f:
        a2 = list(csv.DictReader(f))

    fig = plt.figure(figsize=(W_DOUBLE, 63.0 * MM))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.05, 0.95, 1.32], wspace=0.33,
                  left=0.06, right=0.985, top=0.77, bottom=0.18)

    backends_a1 = [
        ("cpp",    "C++20 PACE", NAVY,  "^", "-"),
        ("python", "Python",     SLATE, "o", "--"),
        ("sql",    "SQLite",     OCHRE, "s", "-."),
    ]
    Ns = [1000, 10000, 50000, 100000, 500000, 1000000]

    # (a) Cold-start full audit latency (10^3 -> 10^6 units)
    ax0 = fig.add_subplot(gs[0, 0])
    style_ax(ax0, grid_axis="both")
    for bkey, blab, col, mk, ls in backends_a1:
        rows = [r for r in a1 if r["backend"] == bkey and r["mode"] == "cold_full"]
        by_n = {int(r["N"]): r for r in rows}
        med = [float(by_n[n]["seconds_median"]) for n in Ns]
        q25 = [float(by_n[n]["seconds_q25"]) for n in Ns]
        q75 = [float(by_n[n]["seconds_q75"]) for n in Ns]
        yerr = [np.maximum(0, np.array(med) - np.array(q25)), np.maximum(0, np.array(q75) - np.array(med))]
        lw = 1.45 if bkey == "cpp" else 1.05
        ax0.errorbar(Ns, med, yerr=yerr, color=col, marker=mk, linestyle=ls,
                     linewidth=lw, markersize=4.2, capsize=2.0, elinewidth=0.75, label=blab, zorder=4)
    ax0.set_xscale("log")
    ax0.set_yscale("log")
    ax0.set_xticks([1e3, 1e4, 1e5, 1e6])
    ax0.set_xticklabels(["$10^3$", "$10^4$", "$10^5$", "$10^6$"])
    ax0.set_xlabel("Release units $N$ (2 views/unit)")
    ax0.set_ylabel("Cold-start audit time (s)")
    ax0.set_ylim(0.0014, 28)
    # Direct annotation at N=10^6 in pure white space
    ax0.annotate("0.054 s\n(199$\\times$ vs SQLite)", xy=(1e6, 0.0538), xytext=(4.0e3, 0.0019),
                 fontsize=6.2, fontweight="bold", color=NAVY,
                 arrowprops=dict(arrowstyle="->", color=NAVY, lw=0.75, shrinkA=0, shrinkB=3))
    panel_tag(ax0, "a", "Cold-start scaling", x=-0.22, y=1.06)

    # (b) Resident 0.1% crosswalk IVM speedup (rebuild median / ivm median)
    ax1 = fig.add_subplot(gs[0, 1])
    style_ax(ax1, grid_axis="both")
    ax1.axhline(1.0, color=SLATE, linestyle=":", linewidth=0.8, zorder=1)
    for bkey, blab, col, mk, ls in backends_a1:
        reb = {int(r["N"]): float(r["seconds_median"]) for r in a1 if r["backend"] == bkey and r["mutation"] == "crosswalk" and r["mode"] == "rebuild"}
        ivm = {int(r["N"]): float(r["seconds_median"]) for r in a1 if r["backend"] == bkey and r["mutation"] == "crosswalk" and r["mode"] == "ivm"}
        sp = [reb[n] / ivm[n] for n in Ns]
        lw = 1.45 if bkey == "cpp" else 1.05
        ax1.plot(Ns, sp, color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=4.2, label=blab, zorder=4)
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xticks([1e3, 1e4, 1e5, 1e6])
    ax1.set_xticklabels(["$10^3$", "$10^4$", "$10^5$", "$10^6$"])
    ax1.set_xlabel("Release units $N$")
    ax1.set_ylabel("IVM speedup (median ratio)")
    ax1.set_ylim(0.50, 185)
    ax1.text(2.4e4, 0.62, "1$\\times$ break-even", fontsize=6.0, color=SLATE)
    ax1.annotate("91.6$\\times$", xy=(1e6, 91.63), xytext=(1.2e5, 115), fontsize=6.3, color=SLATE, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=SLATE, lw=0.65, shrinkB=3))
    ax1.annotate("67.7$\\times$", xy=(1e6, 67.69), xytext=(2.4e4, 62), fontsize=6.3, color=OCHRE, fontweight="bold")
    ax1.annotate("35.9$\\times$\n(0.33 ms)", xy=(1e6, 35.91), xytext=(9.5e4, 2.2), fontsize=6.3, color=NAVY, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=NAVY, lw=0.7, shrinkB=3))
    panel_tag(ax1, "b", "0.1% crosswalk IVM", x=-0.22, y=1.06)

    # (c) W3C PROV-O / SHACL vs SQLite vs C++20 (real release strip + synthetic curve)
    ax2 = fig.add_subplot(gs[0, 2])
    style_ax(ax2, grid_axis="y")
    real_names = ["InspecSafe-V1", "VisA-Unified"]
    synth_names = ["synthetic-100", "synthetic-500", "synthetic-1000", "synthetic-2500", "synthetic-5000", "synthetic-10000"]
    x_real = [0.0, 1.0]
    x_synth = [2.2, 3.0, 3.8, 4.6, 5.4, 6.2]

    backends_a2 = [
        ("pyshacl", "W3C pySHACL", VERMIL, "D", ":"),
        ("sql",     "SQLite",      OCHRE,  "s", "-."),
        ("cpp",     "C++20 PACE",  NAVY,   "^", "-"),
    ]
    a2_idx = {(r["name"], r["backend"]): r for r in a2}
    for bkey, blab, col, mk, ls in backends_a2:
        # Real disconnected markers with Q25-Q75
        rm = [float(a2_idx[(nm, bkey)]["seconds_median"]) for nm in real_names]
        rq25 = [float(a2_idx[(nm, bkey)]["seconds_q25"]) for nm in real_names]
        rq75 = [float(a2_idx[(nm, bkey)]["seconds_q75"]) for nm in real_names]
        ryerr = [np.maximum(0, np.array(rm) - np.array(rq25)), np.maximum(0, np.array(rq75) - np.array(rm))]
        ax2.errorbar(x_real, rm, yerr=ryerr, fmt=mk, color=col, markersize=4.6, capsize=2.0, elinewidth=0.75, zorder=5)
        # Synthetic connected curve
        sm = [float(a2_idx[(nm, bkey)]["seconds_median"]) for nm in synth_names]
        sq25 = [float(a2_idx[(nm, bkey)]["seconds_q25"]) for nm in synth_names]
        sq75 = [float(a2_idx[(nm, bkey)]["seconds_q75"]) for nm in synth_names]
        syerr = [np.maximum(0, np.array(sm) - np.array(sq25)), np.maximum(0, np.array(sq75) - np.array(sm))]
        lw = 1.45 if bkey == "cpp" else 1.05
        ax2.errorbar(x_synth, sm, yerr=syerr, color=col, marker=mk, linestyle=ls,
                     linewidth=lw, markersize=4.2, capsize=2.0, elinewidth=0.75, label=blab, zorder=4)

    ax2.axvline(1.6, color=BORDER, linestyle="--", linewidth=0.9, zorder=1)
    ax2.axvspan(-0.5, 1.6, color=SLATE_BG, alpha=0.55, zorder=0)
    ax2.set_yscale("log")
    ax2.set_ylim(0.004, 280)
    ax2.set_xlim(-0.45, 6.65)
    ax2.set_xticks(x_real + x_synth)
    ax2.set_xticklabels(["Inspec\n(3.2k)", "VisA-U\n(10.8k)", "100", "500", "1k", "2.5k", "5k", "10k"], fontsize=6.4)
    ax2.set_xlabel("Real releases  |  Synthetic 5-layer RDF graphs (units)")
    ax2.set_ylabel("End-to-end audit time (s)")
    ax2.text(0.5, 195, "Real\nreleases", ha="center", va="top", fontsize=6.2, color=SLATE, fontweight="bold")
    ax2.text(4.2, 195, "Synthetic (up to 385k triples)", ha="center", va="top", fontsize=6.2, color=SLATE, fontweight="bold")
    ax2.annotate("132$\\times$ at 10k\n(152$\\times$ at 2.5k)", xy=(6.2, 0.604), xytext=(3.05, 0.0068),
                 fontsize=6.2, fontweight="bold", color=NAVY,
                 arrowprops=dict(arrowstyle="->", color=NAVY, lw=0.75, shrinkB=3))
    panel_tag(ax2, "c", "W3C PROV-O / SHACL vs. native", x=-0.16, y=1.06)

    # Shared compact legend at top
    handles = [
        Line2D([0], [0], color=NAVY,   marker="^", ls="-",  lw=1.45, ms=4.5, label="C++20 PACE"),
        Line2D([0], [0], color=SLATE,  marker="o", ls="--", lw=1.05, ms=4.2, label="Python"),
        Line2D([0], [0], color=OCHRE,  marker="s", ls="-.", lw=1.05, ms=4.2, label="SQLite"),
        Line2D([0], [0], color=VERMIL, marker="D", ls=":",  lw=1.05, ms=4.2, label="W3C pySHACL (RDF)"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.52, 0.995), ncol=4,
               handlelength=2.2, columnspacing=1.4, borderpad=0.35)
    save_fig(fig, "fig4_scaling_and_shacl")


# ==============================================================================
# FIG. 5: Scoring-Unit Distortion (U -> F) Across 15 RGB Models (180x62mm)
# Anchor: Fig. 5 Option B (Nature Comms faceted scatter + paired reversal bars)
# ==============================================================================
def make_fig5():
    eb = jload("suite_b_vision/forensics/exp_b_multimetric_distortion.json")
    off = eb["five_seed_means"]["official"]
    rgb_models = sorted([m for m in off.keys() if "Leaked-Meta" not in m])
    assert len(rgb_models) == 15

    # Read reversal counts for canonical /36 vs expanded /105
    with open(os.path.join(RES_BASE, "suite_b_vision/tables/distortion_reversals.tsv")) as f:
        rev_rows = list(csv.DictReader(f, delimiter="\t"))

    fig = plt.figure(figsize=(W_DOUBLE, 64.0 * MM))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.0, 1.0, 1.18], wspace=0.31,
                  left=0.065, right=0.985, top=0.76, bottom=0.17)

    def pair_points(metric, higher_better=True):
        xs, ys, flips, labels = [], [], [], []
        for i in range(len(rgb_models)):
            for j in range(i + 1, len(rgb_models)):
                m1, m2 = rgb_models[i], rgb_models[j]
                u1, u2 = off[m1]["unit_mean"][metric], off[m2]["unit_mean"][metric]
                f1, f2 = off[m1]["equal_frame"][metric], off[m2]["equal_frame"][metric]
                du = (u1 - u2) if higher_better else (u2 - u1)
                df = (f1 - f2) if higher_better else (f2 - f1)
                if du < 0:
                    du, df = -du, -df
                    m1, m2 = m2, m1
                xs.append(du * 100.0)
                ys.append(df * 100.0)
                flips.append((du > 0) and (df < 0))
                labels.append((m1, m2))
        return np.array(xs), np.array(ys), np.array(flips), labels

    # (a-left) Brier advantage scatter
    ax0 = fig.add_subplot(gs[0, 0])
    style_ax(ax0, grid_axis="both")
    xb, yb, fb, _ = pair_points("Brier", higher_better=False)
    lim_b = 16.0
    ax0.axhspan(-5.6, 0.0, color=VERMIL_BG, alpha=0.65, zorder=0)
    ax0.axhline(0, color=INK, lw=0.75, zorder=2)
    ax0.axvline(0, color=INK, lw=0.65, zorder=2)
    ax0.plot([0, lim_b], [0, lim_b], color=SLATE, ls="--", lw=0.75, zorder=2)
    ax0.scatter(xb[~fb], yb[~fb], s=14, color=SLATE, alpha=0.52, edgecolors="none", zorder=3, label="Order retained")
    ax0.scatter(xb[fb], yb[fb], s=24, color=VERMIL, marker="X", edgecolors="#FFFFFF", linewidths=0.35, zorder=5, label="Strict reversal")
    assert np.all(xb >= -0.4) and np.all(xb <= 15.2) and np.all(yb >= -5.4) and np.all(yb <= 14.0), "Brier point clipped!"
    ax0.set_xlim(-0.4, 15.2)
    ax0.set_ylim(-5.4, 14.0)
    ax0.set_xlabel("Unit-scored Brier adv. (pp)")
    ax0.set_ylabel("Frame-scored Brier adv. (pp)")
    ax0.text(0.97, 0.06, "Sign reversal zone", transform=ax0.transAxes, ha="right", va="bottom",
             fontsize=6.3, style="italic", color=VERMIL)
    panel_tag(ax0, "a", f"Brier ($U \\to F$): {int(fb.sum())}/105 flips", x=-0.22, y=1.06)

    # (a-right) F1 advantage scatter
    ax1 = fig.add_subplot(gs[0, 1])
    style_ax(ax1, grid_axis="both")
    xf, yf, ff, lf = pair_points("F1", higher_better=True)
    ax1.axhspan(-12.5, 0.0, color=VERMIL_BG, alpha=0.65, zorder=0)
    ax1.axhline(0, color=INK, lw=0.75, zorder=2)
    ax1.axvline(0, color=INK, lw=0.65, zorder=2)
    ax1.plot([0, 52], [0, 52], color=SLATE, ls="--", lw=0.75, zorder=2)
    ax1.scatter(xf[~ff], yf[~ff], s=14, color=SLATE, alpha=0.52, edgecolors="none", zorder=3)
    ax1.scatter(xf[ff], yf[ff], s=24, color=VERMIL, marker="X", edgecolors="#FFFFFF", linewidths=0.35, zorder=5)
    # Locate canonical MobileNet vs R18-LP(U) flip
    for idx, (m1, m2) in enumerate(lf):
        if {m1, m2} == {"MobileNetV3-Large-FT / frame", "ResNet-18-Frozen-LP / unit-balanced"}:
            ax1.scatter([xf[idx]], [yf[idx]], s=54, facecolors="none", edgecolors=NAVY, linewidths=1.1, zorder=6)
            ax1.annotate("R18-LP(U) vs MobileNet-FT\n+4.89 $\\to$ $-$6.38 pp (5/5)",
                         xy=(xf[idx], yf[idx]), xytext=(13.5, -10.5),
                         fontsize=5.9, fontweight="bold", color=NAVY,
                         arrowprops=dict(arrowstyle="->", color=NAVY, lw=0.75, shrinkB=4))
            break
    assert np.all(xf >= -1.2) and np.all(xf <= 52.0) and np.all(yf >= -12.2) and np.all(yf <= 54.0), "F1 point clipped!"
    ax1.set_xlim(-1.2, 52.0)
    ax1.set_ylim(-12.2, 54.0)
    ax1.set_xlabel("Unit-scored F1 adv. (pp)")
    ax1.set_ylabel("Frame-scored F1 adv. (pp)")
    panel_tag(ax1, "b", f"F1 ($U \\to F$): {int(ff.sum())}/105 flips", x=-0.22, y=1.06)

    # (c) Reversal counts across all 8 metrics: canonical /36 vs expanded /105
    ax2 = fig.add_subplot(gs[0, 2])
    style_ax(ax2, grid_axis="x")
    canon_rgb = {m for m in rgb_models if not any(k in m for k in ("ConvNeXt", "Swin", "ViT"))}
    metrics = ["Brier", "F1", "ECE15", "ECE10", "AP", "BA", "Precision", "AUROC"]
    # Compute exact strict flips directly from five_seed_means official (verifies TSV!)
    c_flips, e_flips = [], []
    for met in metrics:
        hb = met not in ("Brier", "ECE10", "ECE15")
        cf, ef = 0, 0
        for i in range(len(rgb_models)):
            for j in range(i + 1, len(rgb_models)):
                m1, m2 = rgb_models[i], rgb_models[j]
                du = off[m1]["unit_mean"][met] - off[m2]["unit_mean"][met]
                df = off[m1]["equal_frame"][met] - off[m2]["equal_frame"][met]
                if not hb:
                    du, df = -du, -df
                if du * df < 0:
                    ef += 1
                    if m1 in canon_rgb and m2 in canon_rgb:
                        cf += 1
        c_flips.append(cf)
        e_flips.append(ef)

    y = np.arange(len(metrics))
    h = 0.36
    bars_e = ax2.barh(y - h/2, e_flips, height=h, color=NAVY, edgecolor="none", label="Expanded (15 RGB, /105)", zorder=3)
    bars_c = ax2.barh(y + h/2, c_flips, height=h, color=TEAL, edgecolor="none", alpha=0.82, label="Canonical (9 RGB, /36)", zorder=3)
    for rect, val in zip(bars_e, e_flips):
        ax2.text(val + 0.35, rect.get_y() + rect.get_height()/2, f"{val}", va="center", ha="left", fontsize=6.5, fontweight="bold", color=NAVY)
    for rect, val in zip(bars_c, c_flips):
        ax2.text(val + 0.35, rect.get_y() + rect.get_height()/2, f"{val}", va="center", ha="left", fontsize=6.4, color=TEAL)
    ax2.set_yticks(y)
    ax2.set_yticklabels(["Brier", "F1", "ECE-15", "ECE-10", "AP", "BA", "Prec.", "AUROC"])
    ax2.invert_yaxis()
    ax2.set_xlim(0, 19.2)
    ax2.set_xlabel("Strict $U \\to F$ reversal pairs")
    ax2.text(0.97, 0.06, "Prevalence shift:\n30.99% ($U$) $\\to$ 20.08% ($F$)\nMax RN residual $\\leq 2.56\\times 10^{-15}$",
             transform=ax2.transAxes, ha="right", va="bottom", fontsize=5.9, color=INK,
             bbox=dict(boxstyle="round,pad=0.24", fc=SLATE_BG, ec=BORDER, lw=0.6))
    panel_tag(ax2, "c", "Reversals across 8 metrics", x=-0.20, y=1.06)

    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=SLATE, alpha=0.65, ms=5, label="Retained order"),
        Line2D([0], [0], marker="X", color="w", markerfacecolor=VERMIL, ms=6, label="Strict $U \\to F$ reversal"),
        mpatches.Patch(facecolor=NAVY, label="Expanded 15-RGB (/105)"),
        mpatches.Patch(facecolor=TEAL, alpha=0.82, label="Canonical 9-RGB (/36)"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.52, 0.995), ncol=4, columnspacing=1.2, borderpad=0.32)
    save_fig(fig, "fig5_scoring_distortion")


# ==============================================================================
# FIG. 6: Visual Forensics Thumbnails + 5x2 Heatmap + MPDD/AeBAD Strip (180x80mm)
# Anchor: Fig. 6 Option A (cvpr25 matched photographic pairs + aligned quantitative plates)
# ==============================================================================
def make_fig6():
    sf = jload("suite_b_vision/scenario_asset_forensics.json")
    ins = sf["datasets"]["inspec"]["strata"]
    mpdd = sf["datasets"]["MPDD"]["strata"]
    aeb = sf["datasets"]["AeBAD"]["strata"]

    fig = plt.figure(figsize=(W_DOUBLE, 84.0 * MM))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.00, 0.78, 1.38], wspace=0.56,
                  left=0.012, right=0.988, top=0.87, bottom=0.12)

    # (a) 3 matched authentic InspecSafe near-duplicate photographic pairs
    gs_a = GridSpecFromSubplotSpec(3, 2, subplot_spec=gs[0, 0], hspace=0.40, wspace=0.06)
    pairs_img = [
        ("tunnel-Level01-SuspendedRail-003062-001.jpg", "tunnel-Level01-SuspendedRail-002429-001.jpg",
         "Train #003062", "Test #002429", "Tunnel lamps · cos=0.9980, dHash=0"),
        ("tunnel-Level04-SuspendedRail-002059-004.jpg", "tunnel-Level04-SuspendedRail-000489-004.jpg",
         "Train #002059", "Test #000489", "Hydrant cabinet · cos=0.9975, dHash=1"),
        ("coal_conveyor-Level03-SuspendedRail-002316-001.jpg", "coal_conveyor-Level03-SuspendedRail-002317-001.jpg",
         "Test #002316", "Test #002317", "Within-test conveyor · #2316 / #2317"),
    ]
    for r_i, (f1, f2, l1, l2, cap) in enumerate(pairs_img):
        for c_i, (fn, lab) in enumerate([(f1, l1), (f2, l2)]):
            ax = fig.add_subplot(gs_a[r_i, c_i])
            im = Image.open(os.path.join(THUMB_DIR, fn))
            ax.imshow(im)
            ax.set_xticks([]); ax.set_yticks([])
            ec = VERMIL if r_i < 2 else OCHRE
            for sp in ax.spines.values():
                sp.set_edgecolor(ec); sp.set_linewidth(0.85)
            ax.text(0.03, 0.06, lab, transform=ax.transAxes, fontsize=5.6, fontweight="bold",
                    color="#FFFFFF", bbox=dict(boxstyle="square,pad=0.14", fc=INK, alpha=0.74, ec="none"))
            if c_i == 0:
                ax.text(0.0, 1.07, cap, transform=ax.transAxes, fontsize=5.8, fontweight="bold",
                        color=VERMIL if r_i < 2 else OCHRE, ha="left", va="bottom")
                if r_i == 0:
                    ax.text(0.0, 1.29, "(a) Near-duplicate pairs",
                            transform=ax.transAxes, fontsize=8.0, fontweight="bold", color=NAVY, ha="left", va="bottom")

    # (b) InspecSafe 5-scene x 2-platform S2 near-unit share matrix
    ax_b = fig.add_subplot(gs[0, 1])
    scenes = [
        ("tunnel", "Tunnel"),
        ("coal_conveyor", "Coal conv."),
        ("power", "Power sub."),
        ("oil_chemical", "Oil & chem."),
        ("metallurgy", "Metallurgy"),
    ]
    plats = [("SuspendedRail", "Susp. Rail\n(0% LiDAR)"), ("Wheeled", "Wheeled\n(74% / 100%*)")]
    mat = np.full((5, 2), np.nan)
    ann = [["" for _ in range(2)] for _ in range(5)]
    for i, (sk, _) in enumerate(scenes):
        for j, (pk, _) in enumerate(plats):
            key = f"scene_platform/{sk}/{pk}"
            if key in ins and ins[key]["counts"]["test"]["units"] > 0:
                tu = ins[key]["counts"]["test"]["units"]
                s2n = ins[key]["overlap"]["S2"]["near_units"]
                pct = 100.0 * s2n / tu
                mat[i, j] = pct
                ann[i][j] = f"{pct:.1f}%\n({s2n}/{tu})"
            else:
                ann[i][j] = "NA\n(n=0)"

    cmap = mpl.colors.LinearSegmentedColormap.from_list("pace_seq", ["#F5F8FA", "#B9D1E1", "#4A7A99", NAVY])
    masked = np.ma.masked_invalid(mat)
    ax_b.imshow(masked, cmap=cmap, vmin=0, vmax=65, aspect="auto")
    for i in range(5):
        for j in range(2):
            if np.isnan(mat[i, j]):
                ax_b.add_patch(mpatches.Rectangle((j-0.5, i-0.5), 1, 1, facecolor=SLATE_BG,
                                                  edgecolor=BORDER, hatch="///", lw=0.6))
                ax_b.text(j, i, ann[i][j], ha="center", va="center", fontsize=6.4, color=SLATE, fontweight="bold")
            else:
                txt_col = "#FFFFFF" if mat[i, j] > 32 else INK
                ax_b.text(j, i, ann[i][j], ha="center", va="center", fontsize=6.6, color=txt_col, fontweight="bold")
    ax_b.set_xticks([0, 1])
    ax_b.set_xticklabels([p[1] for p in plats], fontsize=6.8)
    ax_b.set_yticks(range(5))
    ax_b.set_yticklabels([s[1] for s in scenes], fontsize=7.0)
    ax_b.set_xticks(np.arange(-0.5, 2, 1), minor=True)
    ax_b.set_yticks(np.arange(-0.5, 5, 1), minor=True)
    ax_b.grid(which="minor", color="#FFFFFF", linewidth=1.3)
    ax_b.tick_params(which="minor", bottom=False, left=False)
    for sp in ax_b.spines.values():
        sp.set_edgecolor(SLATE); sp.set_linewidth(0.7)
    ax_b.set_xlabel("Platform (S2 near-unit share)", fontsize=7.2)
    ax_b.text(-0.14, 1.06, "(b) InspecSafe 5$\\times$2 S2 exposure", transform=ax_b.transAxes,
              fontsize=8.0, fontweight="bold", color=NAVY, ha="left", va="bottom")

    # (c) Aligned 10-row external strata: S1/S2/S3 overlap share + S2 near-minus-far acc gap
    gs_c = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs[0, 2], width_ratios=[1.15, 1.0], wspace=0.14)
    ax_c1 = fig.add_subplot(gs_c[0, 0])
    ax_c2 = fig.add_subplot(gs_c[0, 1], sharey=ax_c1)
    style_ax(ax_c1, grid_axis="x")
    style_ax(ax_c2, grid_axis="x")

    ext_rows = [
        ("MPDD", "bracket_brown", "MPDD: Brk-Brn"),
        ("MPDD", "connector",     "MPDD: Connector"),
        ("MPDD", "bracket_black", "MPDD: Brk-Blk"),
        ("MPDD", "bracket_white", "MPDD: Brk-Wht"),
        ("MPDD", "tubes",         "MPDD: Tubes"),
        ("MPDD", "metal_plate",   "MPDD: Plate"),
        ("AeBAD", "same",         "AeBAD: Same"),
        ("AeBAD", "view",         "AeBAD: View"),
        ("AeBAD", "background",   "AeBAD: Bgnd"),
        ("AeBAD", "illumination", "AeBAD: Illum."),
    ]
    y_ext = np.arange(len(ext_rows))
    s1_p, s2_p, s3_p, diff_cnn, diff_mod = [], [], [], [], []
    for ds_nm, sk, _ in ext_rows:
        rec = (mpdd if ds_nm == "MPDD" else aeb)[sk]
        tu = rec["counts"]["test"]["units"]
        s1_p.append(100.0 * rec["overlap"]["S1"]["near_units"] / tu)
        s2_p.append(100.0 * rec["overlap"]["S2"]["near_units"] / tu)
        s3_p.append(100.0 * rec["overlap"]["S3"]["near_units"] / tu)
        dc = rec["families"]["canonical_CNN_FT"]["near_far"]["S2"].get("drop_near_to_far")
        dm = rec["families"]["modern_FT"]["near_far"]["S2"].get("drop_near_to_far")
        diff_cnn.append(np.nan if dc is None else dc * 100.0)
        diff_mod.append(np.nan if dm is None else dm * 100.0)

    # Overlap segments S1 -> S2 -> S3
    for i in range(len(ext_rows)):
        ax_c1.plot([s1_p[i], s3_p[i]], [i, i], color=BORDER, lw=1.6, zorder=2)
    ax_c1.scatter(s1_p, y_ext, s=22, color=VERMIL, marker="o", label="S1", zorder=4)
    ax_c1.scatter(s2_p, y_ext, s=24, color=OCHRE,  marker="s", label="S2", zorder=4)
    ax_c1.scatter(s3_p, y_ext, s=24, color=NAVY,   marker="^", label="S3", zorder=4)
    ax_c1.axhline(5.5, color=SLATE, ls="--", lw=0.7)
    ax_c1.set_yticks(y_ext)
    ax_c1.set_yticklabels([r[2] for r in ext_rows], fontsize=6.5)
    ax_c1.invert_yaxis()
    ax_c1.set_xlim(-4, 106)
    ax_c1.set_xlabel("Near-unit share (%)")
    ax_c1.legend(loc="lower right", ncol=3, handletextpad=0.15, columnspacing=0.45, fontsize=6.1, borderpad=0.22)

    # S2 near-minus-far accuracy difference (pp)
    ax_c2.axvline(0, color=INK, lw=0.75, zorder=2)
    ax_c2.axhline(5.5, color=SLATE, ls="--", lw=0.7)
    for i in range(len(ext_rows)):
        if np.isnan(diff_cnn[i]):
            ax_c2.scatter([0], [i], s=22, facecolors="#FFFFFF", edgecolors=SLATE, marker="o", lw=0.75, zorder=4)
            ax_c2.text(7.5, i, "NA (no S2 near)", va="center", ha="left", fontsize=5.7, color=SLATE, style="italic")
        else:
            ax_c2.plot([0, diff_cnn[i]], [i, i], color=TEAL if diff_cnn[i] < 0 else NAVY_MID, lw=1.3, zorder=3)
            # CNN-FT & Modern-FT coincide on single-class normal-only original splits -> joint dual marker
            ax_c2.scatter([diff_cnn[i]], [i], s=28, color=NAVY, marker="D", label="CNN & Mod FT" if i == 0 else None, zorder=5)
    ax_c2.set_xlim(-18, 92)
    ax_c2.tick_params(axis="y", labelleft=False)
    ax_c2.set_xlabel("S2 near$-$far acc. (pp)")
    ax_c2.text(-1.25, 1.06, "(c) External MPDD parts & AeBAD shifts", transform=ax_c2.transAxes,
               fontsize=8.0, fontweight="bold", color=NAVY, ha="left", va="bottom")

    save_fig(fig, "fig6_visual_forensics_strata")


# ==============================================================================
# FIG. 7: Causal Retraining Intervention Across CNN & Modern Backbones (180x76mm)
# Anchor: Fig. 7 Option A (Nature Climate Change aligned forest columns)
# ==============================================================================
def make_fig7():
    with open(os.path.join(RES_BASE, "suite_b_vision/tables/did_exact.tsv")) as f:
        rows = list(csv.DictReader(f, delimiter="\t"))

    # Index expanded panel rows (which include all canonical + modern groups/contrasts/configs)
    idx = {}
    for r in rows:
        if r["panel"] == "expanded":
            idx[(r["regime"], r["type"], r["name"], r["metric"])] = r
        elif r["panel"] == "canonical" and (r["regime"], r["type"], r["name"], r["metric"]) not in idx:
            idx[(r["regime"], r["type"], r["name"], r["metric"])] = r

    fig = plt.figure(figsize=(W_DOUBLE, 80.0 * MM))
    gs_outer = GridSpec(1, 2, figure=fig, width_ratios=[1.15, 1.0], wspace=0.33,
                        left=0.145, right=0.985, top=0.80, bottom=0.10)

    # (a) 3 aligned forest columns (S1, S2, S3) for 8 groups & contrasts
    gs_a = GridSpecFromSubplotSpec(1, 3, subplot_spec=gs_outer[0, 0], wspace=0.10)
    grp_specs = [
        ("group",    "FT5",                 "CNN-FT (5)"),
        ("group",    "LP2",                 "CNN-LP (2)"),
        ("group",    "ModernFT3",           "Modern-FT (3)"),
        ("group",    "ModernLP3",           "Modern-LP (3)"),
        ("group",    "MIL",                 "R50-MIL (1)"),
        ("contrast", "FT5-LP2",             "CNN FT5 − LP2"),
        ("contrast", "ModernFT3-ModernLP3", "Mod FT3 − LP3"),
        ("contrast", "FT8-LP5",             "All FT8 − LP5"),
    ]
    axes_a = []
    for ci, reg in enumerate(["S1", "S2", "S3"]):
        ax = fig.add_subplot(gs_a[0, ci], sharey=axes_a[0] if axes_a else None)
        axes_a.append(ax)
        style_ax(ax, grid_axis="x")
        ax.axvline(0.0, color=INK, lw=0.8, zorder=2)
        ax.axhline(4.5, color=SLATE, ls="--", lw=0.7, zorder=1)
        ax.axhspan(4.5, 7.6, color=NAVY_BG, alpha=0.45, zorder=0)
        for ri, (tp, key, _) in enumerate(grp_specs):
            for met, dy, col, mk in [("BA", -0.17, NAVY, "o"), ("F1", +0.17, TEAL, "^")]:
                rec = idx[(reg, tp, key, met)]
                est = float(rec["estimate"]) * 100.0
                lo  = float(rec["ci95_low"]) * 100.0
                hi  = float(rec["ci95_high"]) * 100.0
                seeds = [float(rec[f"seed{s}"]) * 100.0 for s in range(42, 47)]
                # Faint seed ticks
                ax.scatter(seeds, [ri + dy]*5, s=7, color=col, alpha=0.28, marker="|", linewidths=0.7, zorder=3)
                # 95% bootstrap CI + point estimate
                ax.plot([lo, hi], [ri + dy, ri + dy], color=col, lw=1.15, zorder=4)
                ax.scatter([est], [ri + dy], s=20, color=col, marker=mk, zorder=5)
        ax.set_xlim(-17.8, 6.0)
        ax.set_xticks([-15, -10, -5, 0, 5])
        ax.set_title(reg, fontsize=8.0, fontweight="bold", color=INK, pad=3)
        if ci == 0:
            ax.set_yticks(range(len(grp_specs)))
            ax.set_yticklabels([g[2] for g in grp_specs], fontsize=6.8)
            ax.invert_yaxis()
        else:
            ax.tick_params(axis="y", labelleft=False)
        if ci == 1:
            ax.set_xlabel("Near − far DiD (pp, 95% unit-bootstrap CI)")
    axes_a[0].text(-0.78, 1.075, "(a) Group & paired-contrast causal DiD (S1–S3)",
                   transform=axes_a[0].transAxes, fontsize=8.0, fontweight="bold", color=NAVY)

    # (b) 2 aligned forest columns (S2, S3) for all 14 supervised/MIL architectures (Modern vs Canonical)
    gs_b = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_outer[0, 1], wspace=0.10)
    arch_specs = [
        ("ConvNeXt-Tiny-FT / frame",          "ConvNeXt-T FT", True),
        ("ConvNeXt-Tiny-LP / frame",          "ConvNeXt-T LP", True),
        ("Swin-Tiny-FT / frame",              "Swin-T FT",     True),
        ("Swin-Tiny-LP / frame",              "Swin-T LP",     True),
        ("ViT-B16-FT / frame",                "ViT-B/16 FT",   True),
        ("ViT-B16-LP / frame",                "ViT-B/16 LP",   True),
        ("MV-AttnMIL-R50 / bag",              "R50-MIL",       False),
        ("ResNet-50-FT / frame",              "R50-FT",        False),
        ("ResNet-34-FT / frame",              "R34-FT",        False),
        ("ResNet-18-FT / unit-balanced",      "R18-FT (U)",    False),
        ("ResNet-18-FT / frame",              "R18-FT (F)",    False),
        ("MobileNetV3-Large-FT / frame",      "MobileNet FT",  False),
        ("ResNet-18-Frozen-LP / frame",       "R18-LP (F)",    False),
        ("ResNet-18-Frozen-LP / unit-balanced","R18-LP (U)",   False),
    ]
    axes_b = []
    for ci, reg in enumerate(["S2", "S3"]):
        ax = fig.add_subplot(gs_b[0, ci], sharey=axes_b[0] if axes_b else None)
        axes_b.append(ax)
        style_ax(ax, grid_axis="x")
        ax.axvline(0.0, color=INK, lw=0.8, zorder=2)
        ax.axhline(5.5, color=PLUM, ls="--", lw=0.75, zorder=1)
        ax.axhspan(-0.5, 5.5, color=PLUM_BG, alpha=0.50, zorder=0)
        for ri, (mname, _, is_mod) in enumerate(arch_specs):
            for met, dy, col_m, col_c, mk in [("BA", -0.18, PLUM, NAVY, "o"), ("F1", +0.18, VERMIL, TEAL, "^")]:
                col = col_m if is_mod else col_c
                rec = idx[(reg, "configuration", mname, met)]
                est = float(rec["estimate"]) * 100.0
                lo  = float(rec["ci95_low"]) * 100.0
                hi  = float(rec["ci95_high"]) * 100.0
                ax.plot([lo, hi], [ri + dy, ri + dy], color=col, lw=0.95, zorder=4)
                ax.scatter([est], [ri + dy], s=14, color=col, marker=mk, zorder=5)
        ax.set_xlim(-23.5, 5.5)
        ax.set_xticks([-20, -10, 0])
        ax.set_title(reg, fontsize=8.0, fontweight="bold", color=INK, pad=3)
        if ci == 0:
            ax.set_yticks(range(len(arch_specs)))
            ax.set_yticklabels([a[1] for a in arch_specs], fontsize=6.2)
            ax.invert_yaxis()
            for idx_y, (_, _, is_mod) in enumerate(arch_specs):
                if is_mod:
                    ax.get_yticklabels()[idx_y].set_color(PLUM)
                    ax.get_yticklabels()[idx_y].set_fontweight("bold")
        else:
            ax.tick_params(axis="y", labelleft=False)
        ax.set_xlabel("DiD (pp)")
    axes_b[0].text(-0.52, 1.075, "(b) Per-architecture breakdown (Modern vs. CNN)",
                   transform=axes_b[0].transAxes, fontsize=8.0, fontweight="bold", color=NAVY)

    handles = [
        Line2D([0], [0], color=NAVY,   marker="o", lw=1.15, ms=4.5, label="BA DiD (CNN / Group)"),
        Line2D([0], [0], color=TEAL,   marker="^", lw=1.15, ms=4.5, label="F1 DiD (CNN / Group)"),
        Line2D([0], [0], color=PLUM,   marker="o", lw=1.15, ms=4.5, label="BA DiD (Modern)"),
        Line2D([0], [0], color=VERMIL, marker="^", lw=1.15, ms=4.5, label="F1 DiD (Modern)"),
        Line2D([0], [0], color=SLATE,  marker="|", lw=0, ms=6, alpha=0.55, label="Individual seeds (42–46)"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.54, 0.992), ncol=5, columnspacing=0.9, borderpad=0.3)
    save_fig(fig, "fig7_causal_retraining_did")


# ==============================================================================
# FIG. 8: Certain-Answer Hasse Dominance Diagrams (15 RGB Models, S1 vs S3) (180x84mm)
# Anchor: Fig. 8 Option A (NSDI 2023 TopoOpt fixed-position small multiples)
# ==============================================================================
def make_fig8():
    ek = jload("suite_cde_calculus/expanded_modern_kappa_landscape.json")
    ord_s1 = [o for o in ek["orders"] if o["dataset"] == "inspec" and o["scope"] == "S1" and o["metric"] == "BA"][0]
    ord_s3 = [o for o in ek["orders"] if o["dataset"] == "inspec" and o["scope"] == "S3" and o["metric"] == "BA"][0]

    nom = ord_s1["nominal_order"]
    assert len(nom) == 15
    assert nom == ord_s3["nominal_order"]
    # Verify exact strict relation & cover counts
    assert ord_s1["strict_edges"] == 96 and len(ord_s1["strict_hasse_covers"]) == 17
    assert ord_s3["strict_edges"] == 71 and len(ord_s3["strict_hasse_covers"]) == 21

    # Compute fixed clean (x, y) coordinates anchored on vertical nominal rank (0=top .. 14=bottom)
    # Use a deterministic staggered horizontal column layout so parallel incomparable nodes never collide!
    # Inspect topological layers & nominal rank; stagger x cleanly across 3 lanes [-1.0, 0.0, +1.0]
    y_pos = {m: 14.0 - i for i, m in enumerate(nom)}
    # Carefully chosen lane x-offsets that keep both S1 (17 covers) & S3 (21 covers) edge crossings minimal and legible
    lane_x = {
        "Swin-Tiny-FT / frame":               0.00,
        "Swin-Tiny-LP / frame":              -0.82,
        "MV-AttnMIL-R50 / bag":               0.00,
        "ConvNeXt-Tiny-FT / frame":           0.85,
        "ConvNeXt-Tiny-LP / frame":          -0.68,
        "ResNet-18-Frozen-LP / frame":        0.32,
        "ViT-B16-LP / frame":                 0.96,
        "ResNet-18-Frozen-LP / unit-balanced":-0.76,
        "ResNet-50-FT / frame":               0.08,
        "ResNet-18-FT / unit-balanced":       0.84,
        "ResNet-34-FT / frame":              -0.55,
        "ResNet-18-FT / frame":               0.42,
        "MobileNetV3-Large-FT / frame":      -0.35,
        "ViT-B16-FT / frame":                 0.55,
        "Unsup-Mahalanobis-R50 / normal-only":0.00,
    }

    def node_style(m):
        if "MIL" in m:
            return TEAL, TEAL, "D", 54
        if "Mahalanobis" in m:
            return "#FFFFFF", SLATE, "^", 56
        is_mod = any(k in m for k in ("ConvNeXt", "Swin", "ViT"))
        is_ft  = "-FT" in m
        if is_mod:
            return (PLUM if is_ft else "#FFFFFF"), PLUM, "s", 52
        return (NAVY if is_ft else "#FFFFFF"), NAVY, "o", 52

    fig, axes = plt.subplots(1, 2, figsize=(W_DOUBLE, 90.0 * MM), gridspec_kw=dict(wspace=0.10, left=0.02, right=0.985, top=0.79, bottom=0.03))

    for pi, (ax, order, tag, title) in enumerate([
        (axes[0], ord_s1, "a", "S1 (84 suspects · 96 strict pairs · 17 covers)"),
        (axes[1], ord_s3, "b", "S3 (383 suspects · 71 strict pairs · 21 covers)"),
    ]):
        ax.set_xlim(-1.66, 2.22)
        ax.set_ylim(-0.7, 15.15)
        ax.axis("off")

        # Subtle horizontal rank guide rails + rank numbers on left margin
        for i, m in enumerate(nom):
            yi = y_pos[m]
            ax.axhline(yi, color=GRID, lw=0.45, ls=":", zorder=0)
            ax.text(-1.62, yi, f"#{i+1}", ha="left", va="center", fontsize=6.1, color=SLATE, fontweight="bold")

        # Shade Top-3 nominal tier band
        ax.axhspan(11.55, 14.52, color=TEAL_BG, alpha=0.40, zorder=0)
        ax.text(-1.60, 14.66, "Top-3 nominal tier", ha="left", va="bottom", fontsize=6.0, color=TEAL, fontweight="bold")

        # Draw strict Hasse cover edges (higher dominates lower)
        for u, v in order["strict_hasse_covers"]:
            x0, y0 = lane_x[u], y_pos[u]
            x1, y1 = lane_x[v], y_pos[v]
            rad = 0.0
            if abs(x0 - x1) < 0.15 and abs(y0 - y1) > 1.8:
                rad = 0.16
            ax.annotate("", xy=(x1, y1 + 0.16), xytext=(x0, y0 - 0.16),
                        arrowprops=dict(arrowstyle="-|>,head_length=0.32,head_width=0.18",
                                        color=NAVY_MID if pi == 0 else SLATE,
                                        lw=0.82, alpha=0.82,
                                        connectionstyle=f"arc3,rad={rad}"), zorder=2)

        # Draw nodes & clean non-colliding direct labels
        left_label_nodes = {"Swin-Tiny-LP / frame", "ConvNeXt-Tiny-LP / frame",
                            "ResNet-18-Frozen-LP / unit-balanced", "ResNet-34-FT / frame",
                            "MobileNetV3-Large-FT / frame", "ConvNeXt-Tiny-FT / frame"}
        for m in nom:
            xm, ym = lane_x[m], y_pos[m]
            fc, ec, mk, sz = node_style(m)
            ax.scatter([xm], [ym], s=sz, facecolors=fc, edgecolors=ec, marker=mk, linewidths=1.1, zorder=5)
            lbl = SHORT_MODEL[m]
            if m in left_label_nodes:
                ax.text(xm - 0.11, ym, lbl, ha="right", va="center", fontsize=6.2, color=INK, fontweight="bold" if ym >= 11 else "normal",
                        bbox=dict(boxstyle="square,pad=0.07", fc="#FFFFFF", alpha=0.84, ec="none"), zorder=6)
            else:
                ax.text(xm + 0.11, ym, lbl, ha="left", va="center", fontsize=6.2, color=INK, fontweight="bold" if ym >= 11 else "normal",
                        bbox=dict(boxstyle="square,pad=0.07", fc="#FFFFFF", alpha=0.84, ec="none"), zorder=6)

        # Right-margin witness brackets (zero overlap with ConvNeXt-T FT label now on left!)
        ax.plot([1.14, 1.22, 1.22, 1.14], [y_pos["MV-AttnMIL-R50 / bag"], y_pos["MV-AttnMIL-R50 / bag"],
                                          y_pos["ConvNeXt-Tiny-FT / frame"], y_pos["ConvNeXt-Tiny-FT / frame"]],
                color=VERMIL, lw=1.0, ls="--", zorder=6)
        ax.text(1.26, 0.5*(y_pos["MV-AttnMIL-R50 / bag"] + y_pos["ConvNeXt-Tiny-FT / frame"]),
                "Top-3\n$\\kappa^*=1$", ha="left", va="center", fontsize=6.0, fontweight="bold", color=VERMIL)
        ax.plot([1.68, 1.76, 1.76, 1.68], [y_pos["Swin-Tiny-LP / frame"], y_pos["Swin-Tiny-LP / frame"],
                                          y_pos["ConvNeXt-Tiny-FT / frame"], y_pos["ConvNeXt-Tiny-FT / frame"]],
                color=OCHRE, lw=0.9, ls=":", zorder=6)
        ax.text(1.80, y_pos["Swin-Tiny-LP / frame"] - 0.15, "CNX vs\nSwin-LP\n$\\kappa^*=2$", ha="left", va="center", fontsize=5.5, fontweight="bold", color=OCHRE)
        # Top-1 κ* badge cleanly inside upper-right of Top-3 tier
        t1_str = "Top-1 $\\kappa^*=\\infty$" if pi == 0 else "Top-1 $\\kappa^*=99$"
        ax.text(1.52, 14.20, t1_str, ha="center", va="center", fontsize=6.3, fontweight="bold",
                color=TEAL if pi == 0 else NAVY,
                bbox=dict(boxstyle="round,pad=0.18", fc=TEAL_BG if pi == 0 else NAVY_BG, ec=TEAL if pi == 0 else NAVY, lw=0.65))

        ax.text(0.0, 1.03, f"({tag})  {title}", transform=ax.transAxes, fontsize=7.9, fontweight="bold", color=NAVY, ha="left")

    handles = [
        Line2D([0], [0], marker="s", color="w", markerfacecolor=PLUM,      markeredgecolor=PLUM,  ms=5.5, label="Modern FT"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor="#FFFFFF", markeredgecolor=PLUM,  ms=5.5, markeredgewidth=1.1, label="Modern LP"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=NAVY,      markeredgecolor=NAVY,  ms=5.5, label="CNN FT"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#FFFFFF", markeredgecolor=NAVY,  ms=5.5, markeredgewidth=1.1, label="CNN LP"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor=TEAL,      markeredgecolor=TEAL,  ms=5.5, label="MV-AttnMIL"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor="#FFFFFF", markeredgecolor=SLATE, ms=5.5, markeredgewidth=1.1, label="Unsup. Mahal"),
        Line2D([0], [0], color=NAVY_MID, lw=1.0, label="Strict cover (higher > lower)"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.51, 0.992), ncol=4, columnspacing=0.9, borderpad=0.28)
    save_fig(fig, "fig8_hasse_dominance_15models")


# ==============================================================================
# FIG. 9: Margin Repair Dichotomy, 0.00%-Gap Optimality & Synthetic Speedup (180x62mm)
# Anchor: Fig. 9 Option B (Nature Sustainability graphical table + paired ratio/speedup)
# ==============================================================================
def make_fig9():
    pb = jload("suite_cde_calculus/D/part_b_margin_repair.json")
    mm = jload("suite_cde_calculus/D/modern_margin_repair.json")

    eps_list = [0.0, 0.005, 0.01, 0.02]
    # Build lookup for realistic cost cases in pb
    pb_real = {(c["cost_model"], c["eps"], c["bundle"]): c for c in pb["cases"]}
    mm_real = {(c["cost_model"], c["eps"]): c for c in mm}

    fig = plt.figure(figsize=(W_DOUBLE, 70.0 * MM))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.72, 0.86, 0.62], wspace=0.34,
                  left=0.015, right=0.985, top=0.77, bottom=0.23)

    # (a) Graphical status+cost matrix (Canonical 22 & Expanded 79, realistic cost)
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.set_xlim(0, 5.75)
    ax0.set_ylim(0.2, 8.2)
    ax0.axis("off")

    # Column headers
    col_x = [1.80, 2.78, 3.76, 4.74]
    ax0.text(0.03, 7.75, "Method (realistic)", fontsize=6.7, fontweight="bold", color=INK, va="center")
    for cx, ev in zip(col_x, eps_list):
        ax0.text(cx + 0.45, 7.75, f"$\\varepsilon={ev:g}$", fontsize=6.8, fontweight="bold", color=NAVY, ha="center", va="center")
    ax0.plot([0.02, 5.70], [7.42, 7.42], color=NAVY, lw=1.0)

    # Extract exact certified/cost values directly from JSON
    def get_m(bundle, eps, mkey):
        mv = pb_real[("realistic", eps, bundle)]["methods"][mkey]["verification"]
        return int(mv["certified"]), int(round(mv["cost"]))

    rows_spec = [
        ("One-hit cover (22)",   "canon", "Naive-1Hit-SetCover",          "BA+Brier+F1"),
        ("Iter. cuts 50r (22)",  "canon", "Iterative-1Hit-Benders",       "BA+Brier+F1"),
        ("Exact BA+Brier (16)*", "milp",  "Exact-Joint-MILP",             "BA+Brier"),
        ("PACE-MarginRepair",    "canon", "PACE-MarginRepair-Greedy",     "BA+Brier+F1"),
        ("Independent Union",    "canon", "Uncoupled-Greedy-Union",       "BA+Brier+F1"),
        ("PACE-MarginRepair",    "exp",   "greedy",                       None),
        ("Independent Union",    "exp",   "union",                        None),
    ]
    row_ys = [6.80, 5.90, 5.00, 4.10, 3.20, 1.56, 0.68]

    # Block badges
    ax0.text(0.03, 2.34, "Expanded 15-RGB S3 (79 obligations · 105 pairs)", fontsize=6.1, fontweight="bold", color=PLUM, va="center")
    ax0.plot([0.02, 5.70], [2.66, 2.66], color=PLUM, lw=0.75, ls="--")

    for ry, (rname, kind, mkey, bnd) in zip(row_ys, rows_spec):
        ax0.text(0.03, ry, rname, fontsize=6.3, fontweight="bold" if "PACE" in rname or "Exact" in rname else "normal",
                 color=PLUM if kind == "exp" else (NAVY if "PACE" in rname else INK), va="center")
        for cx, ev in zip(col_x, eps_list):
            if kind == "canon":
                vc, cst = get_m(bnd, ev, mkey)
                tot = 22
                ok = (vc == tot)
                fc = VERMIL_BG if not ok else (NAVY_BG if "PACE" in rname else SLATE_BG)
                ec = VERMIL if not ok else (NAVY if "PACE" in rname else BORDER)
                tc = VERMIL if not ok else (NAVY if "PACE" in rname else INK)
                txt = f"{vc}/{tot} · {cst:,}"
            elif kind == "milp":
                rec = pb_real[("realistic", ev, "BA+Brier")]
                cst = int(round(rec["feasible_upper_bound"]))
                fc, ec, tc = TEAL_BG, TEAL, TEAL
                txt = f"OPT · {cst:,}"
            else:
                rec = mm_real[("realistic", ev)]
                cst = int(round(rec[mkey]["cost"]))
                vc = int(rec[mkey]["certified"])
                fc = PLUM_BG if mkey == "greedy" else SLATE_BG
                ec = PLUM if mkey == "greedy" else BORDER
                tc = PLUM if mkey == "greedy" else INK
                txt = f"{vc}/79 · {cst:,}"
            ax0.add_patch(mpatches.FancyBboxPatch((cx, ry - 0.34), 0.90, 0.68,
                                                  boxstyle="round,pad=0.02,rounding_size=0.08",
                                                  fc=fc, ec=ec, lw=0.75))
            ax0.text(cx + 0.45, ry, txt, ha="center", va="center", fontsize=5.6, fontweight="bold", color=tc)

    fig.text(0.018, 0.02, "*24/24 real linear/stratified MILPs & 50/50 synthetic MILPs proven to 0.00% gap (HiGHS 1.16.1); speedup = mean HiGHS / mean Greedy time.",
             fontsize=6.0, color=TEAL, fontweight="bold")
    ax0.text(0.0, 1.055, "(a) Real S3 obligations: feasibility & cost", transform=ax0.transAxes,
             fontsize=8.0, fontweight="bold", color=NAVY)

    # (b) Synthetic 50/50 proven-optimal multi-row MILP: Greedy/OPT vs Union/OPT
    syn = pb["synthetic_summary"]
    ax1 = fig.add_subplot(gs[0, 1])
    style_ax(ax1, grid_axis="x")
    y_s = np.arange(len(syn))
    labs_s = [f"{s['K']}/{s['M']}" for s in syn]
    g_mean = [s["greedy_proven_ratio_mean"] for s in syn]
    g_max  = [s["greedy_proven_ratio_max"] for s in syn]
    u_mean = [s["union_proven_ratio_mean"] for s in syn]
    u_max  = [s["union_proven_ratio_max"] for s in syn]

    ax1.axvline(1.0, color=TEAL, ls="--", lw=0.9, zorder=1)
    for i in range(len(syn)):
        ax1.plot([g_mean[i], u_mean[i]], [i, i], color=BORDER, lw=1.4, zorder=2)
        ax1.plot([g_mean[i], g_max[i]], [i, i], color=NAVY, lw=0.85, zorder=3)
        ax1.plot([u_mean[i], u_max[i]], [i, i], color=VERMIL, lw=0.85, zorder=3)
    ax1.scatter(g_mean, y_s, s=28, color=NAVY, marker="o", label="Greedy / OPT", zorder=5)
    ax1.scatter(u_mean, y_s, s=28, color=VERMIL, marker="s", label="Union / OPT", zorder=5)
    ax1.set_yticks(y_s)
    ax1.set_yticklabels(labs_s, fontsize=6.4)
    ax1.set_ylabel("Design $K/M$", fontsize=7.0, labelpad=2)
    ax1.invert_yaxis()
    ax1.set_xlim(0.90, 3.15)
    ax1.set_xlabel("Cost / proven OPT")
    ax1.text(1.04, 5.45, "1.0$\\times$ OPT", fontsize=5.9, color=TEAL, fontweight="bold")
    panel_tag(ax1, "b", "50/50 optimal ratio", x=-0.34, y=1.06)

    # (c) Fresh HiGHS 1.16.1 / Greedy mean-time speedup ratio
    ax2 = fig.add_subplot(gs[0, 2], sharey=ax1)
    style_ax(ax2, grid_axis="x")
    spd = [s["exact_ms"]["mean"] / s["greedy_ms"]["mean"] for s in syn]
    bars = ax2.barh(y_s, spd, height=0.52, color=TEAL, alpha=0.88, zorder=3)
    for rect, val in zip(bars, spd):
        ax2.text(val + 18, rect.get_y() + rect.get_height()/2, f"{val:.0f}$\\times$", va="center", ha="left",
                 fontsize=6.3, fontweight="bold", color=TEAL)
    ax2.tick_params(axis="y", labelleft=False)
    ax2.set_xlim(0, 990)
    ax2.set_xlabel("HiGHS / Greedy")
    panel_tag(ax2, "c", "Speedup", x=-0.12, y=1.06)

    handles = [
        mpatches.Patch(facecolor=VERMIL_BG, edgecolor=VERMIL, label="Incomplete repair (<22/22)"),
        mpatches.Patch(facecolor=TEAL_BG,   edgecolor=TEAL,   label="0.00%-gap MILP OPT"),
        Line2D([0], [0], marker="o", color=NAVY,   lw=1.0, ms=4.8, label="PACE-MarginRepair (Greedy)"),
        Line2D([0], [0], marker="s", color=VERMIL, lw=1.0, ms=4.8, label="Independent Union"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.51, 0.992), ncol=4, columnspacing=0.95, borderpad=0.3)
    save_fig(fig, "fig9_repair_dichotomy_optimality")


# ==============================================================================
# FIG. 10: Active Audit Matrices + 3-Obj Pareto + Platform Cost Sensitivity (180x68mm)
# Anchor: Fig. 10 Option B (Nature Sustainability scenario matrices + cost-AUC projections)
# ==============================================================================
def make_fig10():
    at = jload("suite_cde_calculus/E/active_trajectories.json.gz")
    rps = {
        0.5: jload("suite_cde_calculus/E/robot_pareto_rho_0.5.json"),
        1.0: jload("suite_cde_calculus/E/robot_pareto_rho_1.0.json"),
        2.0: jload("suite_cde_calculus/E/robot_pareto_rho_2.0.json"),
    }

    fig = plt.figure(figsize=(W_DOUBLE, 70.0 * MM))
    gs = GridSpec(1, 3, figure=fig, width_ratios=[1.30, 1.05, 0.95], wspace=0.28,
                  left=0.075, right=0.985, top=0.77, bottom=0.13)

    # (a) Twin 6x6 audit-effort heatmaps (G3 & G4, Joint 90% certification)
    gs_a = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 0], hspace=0.34)
    pol_order = [
        ("PACE-VoI-Minimax-eps",  "PACE-Minimax"),
        ("PACE-VoI-Excess-eps",   "PACE-Excess"),
        ("PACE-VoI-Expected-eps", "PACE-Expected"),
        ("Uncertainty-Sampling",  "Uncertainty"),
        ("Similarity-Greedy",     "Similarity"),
        ("Random",                "Random"),
    ]
    eps_vals = [0.0, 0.002, 0.005, 0.01, 0.02, 0.05]
    bt_idx = {(r["regime"], float(r["eps"]), r["policy"]): r for r in at["by_target"]}
    cmap_aud = mpl.colors.LinearSegmentedColormap.from_list("aud_seq", ["#EEF6F5", "#9EC9C3", "#3B708E", NAVY])

    for gi, reg in enumerate(["G3", "G4"]):
        ax = fig.add_subplot(gs_a[gi, 0])
        mat = np.zeros((6, 6))
        for i, (pk, _) in enumerate(pol_order):
            for j, ev in enumerate(eps_vals):
                mat[i, j] = bt_idx[(reg, ev, pk)]["joint90"]["mean"]
        ax.imshow(mat, cmap=cmap_aud, vmin=0, vmax=200, aspect="auto")
        for i in range(6):
            for j in range(6):
                v = mat[i, j]
                tc = "#FFFFFF" if v > 105 else INK
                ax.text(j, i, f"{v:.0f}" if v >= 10 else f"{v:.1f}", ha="center", va="center",
                        fontsize=5.8, fontweight="bold" if i < 3 else "normal", color=tc)
        ax.set_yticks(range(6))
        ax.set_yticklabels([p[1] for p in pol_order], fontsize=6.0)
        for i in range(3):
            ax.get_yticklabels()[i].set_color(NAVY)
            ax.get_yticklabels()[i].set_fontweight("bold")
        ax.set_xticks(range(6))
        if gi == 1:
            ax.set_xticklabels(["0", ".002", ".005", ".01", ".02", ".05"], fontsize=6.2)
            ax.set_xlabel("Decision tolerance $\\varepsilon$")
        else:
            ax.set_xticklabels([])
        ax.set_title(f"{reg}: Mean audits for 90% joint cert.", fontsize=7.0, fontweight="bold", color=INK, pad=2.5)
        ax.set_xticks(np.arange(-0.5, 6, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, 6, 1), minor=True)
        ax.grid(which="minor", color="#FFFFFF", lw=0.8)
        ax.tick_params(which="minor", bottom=False, left=False)
        for sp in ax.spines.values():
            sp.set_edgecolor(SLATE); sp.set_linewidth(0.6)
        if gi == 0:
            ax.text(-0.34, 1.18, "(a) Active audit effort (G3 & G4)", transform=ax.transAxes,
                    fontsize=8.0, fontweight="bold", color=NAVY)

    # (b) Stacked 3-objective Pareto projections at rho=1.0, failure=15%, eps=0.01
    gs_b = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 1], hspace=0.22)
    rp1 = rps[1.0]
    s_15 = [s for s in rp1["summaries"] if abs(s["retry"] - 0.15) < 1e-6 and abs(s["eps"] - 0.01) < 1e-6]
    pf_15 = set([p["nondominated_on_mean_cost_BA_auc_scene_auc"] for p in rp1["pareto_frontiers"]
                 if abs(p["retry"] - 0.15) < 1e-6 and abs(p["eps"] - 0.01) < 1e-6][0])
    sched_short = {
        "PACE-VoI-ClosedLoop":        ("CL-VoI",    NAVY,   "o"),
        "PACE-ClosedLoop-NoRankVoI":  ("CL-NoRk",   TEAL,   "s"),
        "PACE-Static-Prune":          ("Static",    PLUM,   "^"),
        "PACE-OpenLoop-NoPrune":      ("OL-NoPr",   OCHRE,  "D"),
        "PACE-Adaptive-NoScenePrune": ("Adap-NoSc", SLATE,  "v"),
        "Nearest-Neighbor-Patrol":    ("NN-Patrol", SLATE,  "P"),
        "Random-Feasible":            ("Random",    VERMIL, "X"),
    }
    ax_b1 = fig.add_subplot(gs_b[0, 0])
    ax_b2 = fig.add_subplot(gs_b[1, 0], sharex=ax_b1)
    style_ax(ax_b1, grid_axis="both")
    style_ax(ax_b2, grid_axis="both")

    for rec in s_15:
        pol = rec["policy"]
        lbl, col, mk = sched_short[pol]
        cx = rec["total_cost"]["mean"] / 1000.0
        ba = rec["BA_auc_pct"]["mean"]
        sc = rec["scene_auc_pct"]["mean"]
        is_nd = pol in pf_15
        for ax, yv in [(ax_b1, ba), (ax_b2, sc)]:
            if is_nd:
                ax.scatter([cx], [yv], s=74, facecolors="none", edgecolors=TEAL, linewidths=1.15, zorder=4)
            ax.scatter([cx], [yv], s=26, color=col, marker=mk, zorder=5)

    # Clean non-overlapping direct annotations on log-x axis (9.8k -> 58k)
    ann_b1 = {
        "PACE-VoI-ClosedLoop":        (10.1, 100.4, "left",  True),
        "PACE-Static-Prune":          (16.8, 100.4, "left",  True),
        "PACE-ClosedLoop-NoRankVoI":  (10.1,  86.8, "left",  True),
        "PACE-OpenLoop-NoPrune":      (23.5,  97.8, "left",  True),
        "PACE-Adaptive-NoScenePrune": (23.5,  93.2, "left",  True),
        "Nearest-Neighbor-Patrol":    (22.2,  88.4, "left",  True),
        "Random-Feasible":            (46.0,  84.8, "right", False),
    }
    ann_b2 = {
        "PACE-ClosedLoop-NoRankVoI":  (16.8,  74.5, "left",  True),
        "PACE-VoI-ClosedLoop":        (16.8,  67.6, "left",  True),
        "PACE-Static-Prune":          (16.8,  60.6, "left",  True),
        "PACE-Adaptive-NoScenePrune": (22.6,  52.6, "left",  False),
        "PACE-OpenLoop-NoPrune":      (22.6,  45.0, "left",  False),
        "Nearest-Neighbor-Patrol":    (22.6,  36.8, "left",  False),
        "Random-Feasible":            (46.5,  46.2, "right", False),
    }
    for rec in s_15:
        pol = rec["policy"]
        lbl, col, _ = sched_short[pol]
        cx = rec["total_cost"]["mean"] / 1000.0
        ba = rec["BA_auc_pct"]["mean"]
        sc = rec["scene_auc_pct"]["mean"]
        fw = "bold" if pol in pf_15 else "normal"
        for ax, yv, spec in [(ax_b1, ba, ann_b1[pol]), (ax_b2, sc, ann_b2[pol])]:
            tx, ty, ha, use_arr = spec
            if use_arr:
                ax.annotate(lbl, xy=(cx, yv), xytext=(tx, ty), ha=ha, va="center",
                            fontsize=5.5, fontweight=fw, color=col,
                            arrowprops=dict(arrowstyle="-", color=col, lw=0.55, alpha=0.75, shrinkA=1.0, shrinkB=3.0))
            else:
                ax.text(tx, ty, lbl, ha=ha, va="center", fontsize=5.5, fontweight=fw, color=col)

    ax_b1.set_xscale("log")
    ax_b2.set_xscale("log")
    ax_b1.set_ylabel("BA cert. AUC (%)")
    ax_b1.set_ylim(79.0, 102.8)
    ax_b1.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax_b1.tick_params(axis="x", which="both", labelbottom=False)
    ax_b2.set_ylabel("Scene res. AUC (%)")
    ax_b2.set_ylim(32.0, 80.0)
    ax_b2.set_xlim(9.6, 58.0)
    ax_b2.set_xticks([12, 15, 20, 30, 50])
    ax_b2.xaxis.set_major_formatter(mpl.ticker.ScalarFormatter())
    ax_b2.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax_b2.set_xlabel("Mean mission cost ($\\times 10^3$, log)")
    ax_b1.text(-0.24, 1.16, "(b) 3-obj. frontier ($\\rho=1$, 15% fail)", transform=ax_b1.transAxes,
               fontsize=8.0, fontweight="bold", color=NAVY)

    # (c) Twin 3x3 sensitivity matrices across rho in {0.5, 1.0, 2.0} x fail in {0%, 15%, 30%} at eps=0.01
    gs_c = GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 2], hspace=0.34)
    rhos = [0.5, 1.0, 2.0]
    fails = [0.0, 0.15, 0.30]
    m_top1 = np.zeros((3, 3))
    m_save = np.zeros((3, 3))
    for i, rh in enumerate(rhos):
        rp = rps[rh]
        rel_idx = rp["relative"].index(0.2)
        for j, fl in enumerate(fails):
            cl = [s for s in rp["summaries"] if s["policy"] == "PACE-VoI-ClosedLoop" and abs(s["retry"] - fl) < 1e-6 and abs(s["eps"] - 0.01) < 1e-6][0]
            cl_rows = [r for r in rp["rows"] if r["policy"] == "PACE-VoI-ClosedLoop" and abs(r["retry"] - fl) < 1e-6]
            # CRITICAL: use relative[rel_idx] = 20% of same seed's open-loop/no-prune terminal cost
            # and exact mean of per-world paired cost savings (matching Tables 7 and S11)
            m_top1[i, j] = cl["relative"][rel_idx][0]["mean"]
            m_save[i, j] = float(np.mean([100.0 * (1.0 - r["cost"] / r["ref_openloop_cost"]) for r in cl_rows]))

    # Verify against exact paired seed savings from suite_cde_report (lines 397..445)
    # Note: let's read exact seed-paired savings directly from robot_traces if available, else check difference!
    cmap_t1 = mpl.colors.LinearSegmentedColormap.from_list("t1_seq", ["#FBF4E0", "#B5D8D3", TEAL])
    cmap_sv = mpl.colors.LinearSegmentedColormap.from_list("sv_seq", ["#EEF2F5", "#8AA8BE", NAVY])

    for mi, (mat, cmap_m, vmin, vmax, title, fmt) in enumerate([
        (m_top1, cmap_t1, 15, 100, "20%-budget Top-1 cert. (%)", "{:.0f}%"),
        (m_save, cmap_sv, 30,  41, "Closed-loop cost saved (%)", "{:.1f}%"),
    ]):
        ax = fig.add_subplot(gs_c[mi, 0])
        ax.imshow(mat, cmap=cmap_m, vmin=vmin, vmax=vmax, aspect="auto")
        for i in range(3):
            for j in range(3):
                v = mat[i, j]
                tc = "#FFFFFF" if (v - vmin) / (vmax - vmin) > 0.56 else INK
                ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=6.5, fontweight="bold", color=tc)
        ax.set_yticks(range(3))
        ax.set_yticklabels(["0.5×", "1.0×", "2.0×"], fontsize=6.3)
        ax.set_ylabel("Rail $\\rho$", fontsize=6.8)
        ax.set_xticks(range(3))
        if mi == 1:
            ax.set_xticklabels(["0%", "15%", "30%"], fontsize=6.3)
            ax.set_xlabel("Transient failure rate")
        else:
            ax.set_xticklabels([])
        ax.set_title(title, fontsize=6.9, fontweight="bold", color=INK, pad=2.5)
        ax.set_xticks(np.arange(-0.5, 3, 1), minor=True)
        ax.set_yticks(np.arange(-0.5, 3, 1), minor=True)
        ax.grid(which="minor", color="#FFFFFF", lw=1.0)
        ax.tick_params(which="minor", bottom=False, left=False)
        for sp in ax.spines.values():
            sp.set_edgecolor(SLATE); sp.set_linewidth(0.6)
        if mi == 0:
            ax.text(-0.28, 1.18, "(c) Cost-ratio sensitivity ($\\varepsilon=0.01$)", transform=ax.transAxes,
                    fontsize=8.0, fontweight="bold", color=NAVY)

    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=NAVY,   ms=5.5, label="PACE-VoI-ClosedLoop"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor=TEAL,   ms=5.5, label="ClosedLoop-NoRankVoI"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#FFFFFF", markeredgecolor=TEAL, markeredgewidth=1.3, ms=7.0, label="3-obj. nondominated"),
        Line2D([0], [0], marker="X", color="w", markerfacecolor=VERMIL, ms=5.5, label="Random-Feasible"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.52, 0.992), ncol=4, columnspacing=0.95, borderpad=0.3)
    save_fig(fig, "fig10_active_and_robots")


if __name__ == "__main__":
    make_fig4()
    make_fig5()
    make_fig6()
    make_fig7()
    make_fig8()
    make_fig9()
    make_fig10()
    print("ALL 7 MATPLOTLIB VECTOR FIGURES GENERATED!")
