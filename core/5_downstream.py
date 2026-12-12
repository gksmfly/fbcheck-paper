"""5단계. 하류 학습 (4.5절). FB-Check CLEAN 3,352건 대 같은 수 무작위 3,352건으로 KoELECTRA 조항 분류기를 20시드씩 학습하고,
AI Hub 평가 5,150건에서 비교한다. 학습이 있어 GPU가 필요하다.

출력: data/eval/model/aihub_eval_seeds20.json, aihub_eval_seeds20_balanced.json
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.runner import run_module  # noqa: E402


def run(gpu: int = 0) -> None:
    run_module("core.experiments.model.aihub_eval", "--mode", "seeds20", "--gpu", str(gpu))
    run_module("core.experiments.model.aihub_eval_balanced")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0)
    run(ap.parse_args().gpu)
