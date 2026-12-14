# core/experiments/analysis/paper_figures_extra.py
"""논문 그림 2(FB-Check의 기준선 대비 이득). 값은 results/json 집계에서 읽는다(하드코딩 없음). API 0, GPU 0.
그림 1(처리 흐름도)은 손으로 그린 것이라 이 저장소에서 만들지 않는다.

    python -m core.experiments.analysis.paper_figures_extra
출력: results/figures/fig2_gain_forest.png
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from core.experiments.analysis.paper_tables import load_numbers
from util.util import PROJECT_ROOT

OUT = PROJECT_ROOT / "results/figures"
OUT.mkdir(parents=True, exist_ok=True)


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
        ("K1 KFTC decisions vs random", k1["kftc"], *k1["kftc_ci"], ""),
        ("K2 AI Hub vs majority (M2)", k2["aihub"], *k2["aihub_ci"], ""),
        ("K2 UNFAIR-ToS vs majority (M2)", k2["unfair"], *k2["unfair_ci"], ""),
    ]
    fig, ax = plt.subplots(figsize=(4.2, 2.7))
    forest(ax, rows, "Gain of FB-Check (pp, 95% CI)", "F1 gain (percentage points)")
    ax.fill_betweenx([-0.5, 1.5], -1.5, 1.5, color="#f0d9a8", alpha=0.45, lw=0)   # K2 두 행(y=1, 0)에만
    ax.text(0, -0.75, "pre-set equivalence margin\n(+/-1.5 pp, K2 only)", ha="center", va="top", fontsize=5.5)
    ax.set_ylim(-1.7, len(rows) - 0.4)
    fig.tight_layout()
    fig.savefig(OUT / "fig2_gain_forest.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    fig2_gain()
    print("ok")
