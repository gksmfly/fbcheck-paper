"""3단계. 누락 검사 K3. FB-Check가 CLEAN으로 판정한 조항으로 학습한 KoELECTRA 조항 분류기가 위반으로 보는 빈 라벨을 표시한다.
데이터 오류율 = 남긴 조항 중 위반 여부가 전문가 정답과 다른 비율. AI Hub 평가 절반에서 P1(FB-Check) 대 P2(+누락 검사) 비교.
출력: data/eval/label/recall_check.json, recall_check_gpt.json
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core.runner import run_module  # noqa: E402


def run(gpu: int = 0) -> None:
    run_module("core.experiments.model.aihub_eval", "--mode", "cna", "--gpu", str(gpu))  # 분류기 예측 캐시
    run_module("core.experiments.label.recall_check")
    # GPT 라벨 학습 데이터(4,465건)에서는 검사가 작동하지 않았다 (학습 포함, GPU)
    run_module("core.experiments.label.recall_check_gpt", "--train", "--analyze", "--gpu", str(gpu))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, default=0)
    run(ap.parse_args().gpu)
