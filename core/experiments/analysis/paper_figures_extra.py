# core/experiments/analysis/paper_figures_extra.py
"""논문 그림 1(FB-Check 처리 흐름)과 그림 2(기준선 대비 이득). 그림 2의 값은 results/json 집계에서 읽는다. API 0, GPU 0.

    python -m core.experiments.analysis.paper_figures_extra
출력: results/figures/fig1_pipeline.png, fig2_gain_forest.png
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from core.experiments.analysis.paper_tables import load_numbers
from util.util import PROJECT_ROOT

OUT = PROJECT_ROOT / "results/figures"
OUT.mkdir(parents=True, exist_ok=True)


def fig1_pipeline():
    fig, ax = plt.subplots(figsize=(7.2, 2.3))
    ax.axis("off")
    boxes = [
        (0.02, "Clause text", "#e8eef7"),
        (0.22, "Forward\n(label +\nevidence span)", "#dbe7f5"),
        (0.45, "Backward\n(find span\nin clause)", "#dbe7f5"),
        (0.67, "Verify\n(re-judge from\nspan only)", "#dbe7f5"),
        (0.88, "CLEAN /\nNOISE", "#f5e6d3"),
    ]
    for x, t, c in boxes:
        w = 0.17 if x < 0.85 else 0.11
        ax.add_patch(FancyBboxPatch((x, 0.35), w, 0.45, boxstyle="round,pad=0.01", fc=c, ec="black", lw=0.8, transform=ax.transAxes))
        ax.text(x + w / 2, 0.575, t, ha="center", va="center", fontsize=7, transform=ax.transAxes)
    for x0, x1 in [(0.19, 0.22), (0.39, 0.45), (0.62, 0.67), (0.84, 0.88)]:
        ax.annotate("", xy=(x1, 0.575), xytext=(x0, 0.575), xycoords="axes fraction", arrowprops=dict(arrowstyle="->", lw=0.8))
    ax.text(0.45, 0.18, "span missing -> NOISE (snippet_not_found)", ha="center", fontsize=6.5, transform=ax.transAxes)
    ax.text(0.84, 0.18, "label / article mismatch -> NOISE", ha="center", fontsize=6.5, transform=ax.transAxes)
    fig.savefig(OUT / "fig1_pipeline.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def forest(ax, rows, title, xlabel):
    for i, (name, pt, lo, hi, note) in enumerate(rows):
        y = len(rows) - 1 - i
        if lo is not None:
            ax.plot([lo, hi], [y, y], color="black", lw=1.2)
        ax.plot(pt, y, "o", color="#1f5fa8", ms=5)
        ax.text(ax.get_xlim()[1] if False else 0, y, "", fontsize=6)
    ax.axvline(0, color="gray", lw=0.8, ls="--")
    ax.set_yticks(range(len(rows)), [r[0] for r in rows][::-1], fontsize=6.5)
    ax.set_xlabel(xlabel, fontsize=7)
    ax.set_title(title, fontsize=8)
    ax.tick_params(axis="x", labelsize=7)


def fig2_gain():
    n = load_numbers()
    k1, k2 = n["k1"], n["k2"]
    rows = [
        ("K1 AI Hub vs random\n(perm. p<0.0001, no CI)", k1["aihub"], None, None, ""),
        ("K1 UNFAIR-ToS vs random", k1["unfair"], *k1["unfair_ci"], ""),
        ("K1 KFTC-255 vs random", k1["kftc"], *k1["kftc_ci"], ""),
        ("K2 AI Hub vs majority (M2)", k2["aihub"], *k2["aihub_ci"], ""),
        ("K2 UNFAIR-ToS vs majority (M2)", k2["unfair"], *k2["unfair_ci"], ""),
    ]
    fig, ax = plt.subplots(figsize=(4.2, 2.6))
    forest(ax, rows, "Gain of FB-Check (pp, 95% CI)", "F1 gain (percentage points)")
    ax.axvspan(-1.5, 1.5, color="#f0d9a8", alpha=0.35, lw=0)
    ax.text(0, -0.9, "pre-set equivalence\nmargin +/-1.5 pp (K2)", ha="center", va="top", fontsize=5.5)
    ax.set_ylim(-1.5, len(rows) - 0.5)
    fig.tight_layout()
    fig.savefig(OUT / "fig2_gain_forest.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    fig1_pipeline()
    fig2_gain()
    print("ok")
