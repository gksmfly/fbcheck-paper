# core/lib/training/evaluate.py
"""조항 분류기 체크포인트 예측과 건별 F1, 고정 평가셋. (원래 재학습 스크립트에 있던 것 중 논문 파이프라인이 쓰는 부분만 옮겼다.)"""

import json
import os
from pathlib import Path

import numpy as np

from core.lib.training.train_article import LABELED_PATH, load_ftc_gold
from util.util import PROJECT_ROOT, load_jsonl

NOISE_PATH = Path(os.environ.get("NOISE_LABELS", str(PROJECT_ROOT / "data/fb_check/noise.jsonl")))


def predict(model_dir: Path, texts: list[str], gpu: int, batch_size: int = 32) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """체크포인트를 **자기 학습 설정 그대로**(max_len·dev 임계값) 돌린다. 배포가 그렇게 도니까."""
    import torch
    from transformers import AutoTokenizer

    from core.lib.model.electra import ArticleMultiLabelElectra
    from core.lib.training.train_article import ArticleDataset

    metrics = json.loads((model_dir / "metrics.json").read_text(encoding="utf-8"))
    names = list(metrics["article_names"])
    thr = np.array([metrics["thresholds"][a] for a in names], dtype=float)
    max_len = int(metrics["train_config"]["max_len"])
    device = torch.device(f"cuda:{gpu}") if torch.cuda.is_available() else torch.device("cpu")
    tok = AutoTokenizer.from_pretrained(str(model_dir))
    model = ArticleMultiLabelElectra.load(model_dir).to(device).eval()      # 지문 검사가 도는 경로
    ds = ArticleDataset([{"text": t, "articles": [], "group": "g"} for t in texts], tok, max_len, names)
    out = []
    with torch.no_grad():
        for b in torch.utils.data.DataLoader(ds, batch_size=batch_size):
            out.append(torch.sigmoid(model(b["input_ids"].to(device), b["attention_mask"].to(device),
                                           b["token_type_ids"].to(device))).cpu().numpy())
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return np.concatenate(out), thr, names


def f1_rows(pred: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """건별 F1. 예측·정답이 둘 다 비면 0 — 보고값 38.5%(`_sample_f1`)와 같은 정의."""
    tp = (pred & labels).sum(1)
    p = np.where(pred.sum(1) > 0, tp / np.maximum(pred.sum(1), 1), 0.0)
    r = np.where(labels.sum(1) > 0, tp / np.maximum(labels.sum(1), 1), 0.0)
    return np.where(p + r > 0, 2 * p * r / np.maximum(p + r, 1e-12), 0.0)


def eval_sets(holdout_docs: list[str], labels: Path = LABELED_PATH) -> tuple[list[dict], list[dict]]:
    """고정 평가셋 두 개. gold는 FTC 외부 정답, 음성 풀은 **출처로만** 정의한다(라벨로 거르면 순환)."""
    gold = load_ftc_gold("clean")
    held = set(holdout_docs)
    rows = {r["chunk_id"]: r for r in load_jsonl(labels) + load_jsonl(NOISE_PATH)}
    neg = [r for r in rows.values()
           if r.get("source") == "standard_contract"
           and ":".join(str(r["chunk_id"]).split(":")[:2]) in held]
    return gold, neg
