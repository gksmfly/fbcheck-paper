"""논문 재현 진입점.
    python core/run_all.py            # 결과 확인: results/json에서 표·그림만 다시 만든다 (CPU, 원자료 불필요)
    python core/run_all.py --full     # 전체 재현: 1~6단계 (AI Hub 원자료·GPU·로컬 모델 필요)
    python core/run_all.py --full --gpu 1 --vote
"""

import argparse
import subprocess
import sys
import traceback
from pathlib import Path

CORE = Path(__file__).resolve().parent
STEPS = [
    ("1. LLM 라벨 생성과 FB-Check 판정", "1_label_fbcheck.py", True),
    ("2. 비교 기준선(K1, K2)", "2_baselines.py", True),
    ("3. 누락 검사(K3)", "3_recall_check.py", True),
    ("4. 필터링으로 제외된 올바른 라벨", "4_filter_cost.py", False),
    ("5. 하류 학습", "5_downstream.py", True),
    ("6. 표와 그림", "6_tables_figures.py", False),
]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true", help="1~6단계 전부 실행")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--vote", action="store_true", help="2단계에서 투표자 6개를 새로 실행")
    a = ap.parse_args()
    steps = STEPS if a.full else [s for s in STEPS if s[1].startswith("6_")]
    for name, script, uses_gpu in steps:
        print(f"\n{'=' * 60}\n실행: {name}\n{'=' * 60}")
        cmd = [sys.executable, str(CORE / script)]
        if uses_gpu:
            cmd += ["--gpu", str(a.gpu)]
        if script.startswith("2_") and a.vote:
            cmd += ["--vote"]
        try:
            subprocess.run(cmd, check=True)
            print(f"[{name}] 완료")
        except subprocess.CalledProcessError:
            print(f"\n[ERROR] {name} 실행 중 오류가 발생했습니다.")
            traceback.print_exc()
            break
    else:
        print("\nPipeline completed successfully!")
