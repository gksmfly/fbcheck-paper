"""UNFAIR-ToS(영어 약관 문장, 공개 데이터)를 받아 data/eval/public/unfair_tos/{train,validation,test}.jsonl로 저장한다.

LexGLUE의 unfair_tos 설정(HuggingFace `coastalcph/lex_glue`)이며 줄마다 {"id": "<split>-<번호>", "text": 문장, "labels": [유형 번호...]}이다.
이 논문의 평가셋은 위반(labels가 비어 있지 않음) 1,029문장 전부와 같은 수의 무작위 공정 문장이다(core/experiments/label/fbcheck_unfair_tos.py).

    python collector/unfair_tos/download_unfair_tos.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from util.util import PROJECT_ROOT  # noqa: E402

OUT = PROJECT_ROOT / "data/eval/public/unfair_tos"


def main() -> None:
    from datasets import load_dataset

    ds = load_dataset("coastalcph/lex_glue", "unfair_tos")
    OUT.mkdir(parents=True, exist_ok=True)
    for split in ("train", "validation", "test"):
        with open(OUT / f"{split}.jsonl", "w", encoding="utf-8") as f:
            for i, r in enumerate(ds[split]):
                f.write(json.dumps({"id": f"{split}-{i}", "text": r["text"], "labels": list(r["labels"])}, ensure_ascii=False) + "\n")
        print(split, len(ds[split]))


if __name__ == "__main__":
    main()
