"""2단계. 비교 기준선 K1(같은 수 무작위)과 K2(모델 다수결). 1단계의 원본 판정 파일이 필요하다.
K1: 1단계 분석에 포함(fbcheck_aihub, fbcheck_unfair_tos), KFTC 255건은 요건 검증 분석(requirement_post_analysis)에서 계산.
K2: 투표자 6개(gemma3-12b/4b, qwen2.5-vl-3b/7b, qwen3-vl-4b/8b)가 같은 조항을 다시 판단한 뒤 다수결 규칙과 FB-Check를 비교.
출력: data/eval/label/majority_baseline{,_unfair,_excl_err}.json, data/eval/analysis/aihub_grade_strat.json (사후 분석)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.runner import run_module  # noqa: E402

VOTERS = ["gemma3-12b", "gemma3-4b", "qwen2.5-vl-3b", "qwen2.5-vl-7b", "qwen3-vl-4b", "qwen3-vl-8b"]


def run(gpu: int = 0, vote: bool = False) -> None:
    if vote:  # 투표자 실행은 GPU·로컬 모델 가중치가 필요하다. 원출력(e9_raw_*)이 이미 있으면 건너뛴다.
        for v in VOTERS:
            run_module("core.experiments.label.e9_local_labeling", "--population", "aihub", "--forward-only", "--model", v, "--gpu", str(gpu))
        run_module("core.experiments.label.unfair_voters", "--run", "--gpu", str(gpu))
    run_module("core.experiments.kftc.requirement_main_run", "--score")
    run_module("core.experiments.kftc.requirement_post_analysis")
    run_module("core.experiments.label.majority_baseline")
    run_module("core.experiments.label.majority_baseline_unfair")
    run_module("core.experiments.label.majority_baseline_excl_err")
    run_module("core.experiments.analysis.aihub_grade_strat")  # 사후 분석: 위험 등급 층화 이득 2.9%p, High만 남김 43.9


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--vote", action="store_true", help="투표자 6개를 새로 실행(GPU)")
    a = ap.parse_args()
    run(a.gpu, a.vote)
