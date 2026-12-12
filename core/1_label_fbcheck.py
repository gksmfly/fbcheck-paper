"""1단계. LLM 라벨 생성과 FB-Check 판정 (표 3). AI Hub·UNFAIR-ToS 원자료와 GPU가 필요하다.
Forward(라벨·근거) → Backward(근거가 원문에 있는지) → Verify(근거만으로 재판단) → CLEAN/NOISE.
출력: data/eval/label/fbcheck_aihub{_raw.jsonl,.json}, fbcheck_unfair_tos{_raw.jsonl,.json} (집계만 results/json으로 모은다)
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.runner import run_module  # noqa: E402


def run(gpu: int = 0) -> None:
    for mod in ("core.experiments.label.fbcheck_aihub", "core.experiments.label.fbcheck_unfair_tos"):
        run_module(mod, "--run", "--gpu", str(gpu))
        run_module(mod, "--analyze")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0)
    run(ap.parse_args().gpu)
