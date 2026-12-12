"""단계 스크립트가 쓰는 실행 도우미: `python -m 모듈 인자...`를 repo 루트에서 실행하고 실패하면 멈춘다."""
import subprocess
import sys

from util.util import PROJECT_ROOT


def run_module(module: str, *args: str) -> None:
    cmd = [sys.executable, "-m", module, *args]
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=PROJECT_ROOT, check=True)
