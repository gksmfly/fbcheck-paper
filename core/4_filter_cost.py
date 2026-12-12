"""4단계. 필터링으로 제외된 올바른 라벨 (4.4절, 표 6·7). 1단계의 AI Hub 원본 판정 파일을 읽기만 한다. GPU 0.
출력: results/json/filter_cost.json, results/csv/table7_by_article.csv
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.runner import run_module  # noqa: E402


def run() -> None:
    run_module("core.experiments.analysis.paper_tables", "--cost")


if __name__ == "__main__":
    argparse.ArgumentParser().parse_args()
    run()
