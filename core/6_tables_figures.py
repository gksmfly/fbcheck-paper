"""6단계. 논문의 표와 그림을 results/에서 만든다. CPU만 쓰고 원자료가 필요 없다.
data/에 1~5단계 출력이 있으면 집계 파일을 results/json으로 먼저 모은 뒤, results/json에서 표(csv)와 그림(png)을 만든다.
출력: results/csv/table3~7, downstream_balanced.csv, results/figures/fig1_pipeline.png, fig2_gain_forest.png
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.runner import run_module  # noqa: E402

import shutil  # noqa: E402

from util.util import PROJECT_ROOT  # noqa: E402

# 집계만 담긴 파일(조항 문장·라벨 단위 출력 없음). 결과 이름 -> data/ 안의 원래 위치
AGGREGATES = {
    "fbcheck_aihub.json": "data/eval/label/fbcheck_aihub.json",
    "fbcheck_unfair_tos.json": "data/eval/label/fbcheck_unfair_tos.json",
    "majority_baseline.json": "data/eval/label/majority_baseline.json",
    "majority_baseline_unfair.json": "data/eval/label/majority_baseline_unfair.json",
    "majority_baseline_excl_err.json": "data/eval/label/majority_baseline_excl_err.json",
    "recall_check.json": "data/eval/label/recall_check.json",
    "recall_check_gpt.json": "data/eval/label/recall_check_gpt.json",
    "aihub_grade_strat.json": "data/eval/analysis/aihub_grade_strat.json",
    "aihub_eval_seeds20_balanced.json": "data/eval/model/aihub_eval_seeds20_balanced.json",
    "kftc_result.json": "data/eval/requirement_main_run/req-v2-draft/result.json",
    "kftc_post_analysis.json": "data/eval/requirement_main_run/req-v2-draft/post_analysis.json",
}


def collect() -> None:
    out = PROJECT_ROOT / "results/json"
    out.mkdir(parents=True, exist_ok=True)
    for name, src in AGGREGATES.items():
        s = PROJECT_ROOT / src
        if s.exists():
            shutil.copy2(s, out / name)
            print("모음:", name)


def run() -> None:
    collect()
    run_module("core.experiments.analysis.paper_tables")
    run_module("core.experiments.analysis.paper_figures_extra")


if __name__ == "__main__":
    argparse.ArgumentParser().parse_args()
    run()
