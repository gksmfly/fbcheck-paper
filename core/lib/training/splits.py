# core/lib/training/splits.py
"""조항 분류기 학습의 문서 단위 분할 도우미 (train_article.py가 쓴다).

원래 위험 등급 학습 스크립트(train.py)에 있던 것 중 논문 파이프라인이 쓰는 부분만 옮겼다.
"""

import os
from collections import Counter

from sklearn.model_selection import train_test_split

from util.util import load_logger

logger = load_logger("splits.log")


BASE_MODEL = os.environ.get("BASE_MODEL", "monologg/koelectra-base-v3-discriminator")


def _document_group(chunk_id: str | None, fallback: str) -> str:
    """`chunk_id`(`source:문서ID:순번`)에서 문서 식별자(`source:문서ID`)를 뽑는다.

    예: `ftc_case:2021약관0294:0` → `ftc_case:2021약관0294`
    구조가 다르면 chunk_id를 그대로(=조항 단위로) 쓴다 — 문서 단위로 묶지 못하더라도
    최소한 증강 쌍은 붙어 있게 된다.
    """
    if not chunk_id:
        return fallback
    parts = chunk_id.split(":")
    return ":".join(parts[:2]) if len(parts) >= 3 else chunk_id


_MIN_LEAK_LEN = 30  # 이보다 짧은 문구는 우연히 겹치므로 누수 판정에서 제외


def _count_contained(val_recs: list[dict], train_texts: set[str]) -> list[int]:
    """검증 레코드 중 학습 문장을 통째로 품고 있는 것들의 인덱스."""
    long_train = [t for t in train_texts if len(t) >= _MIN_LEAK_LEN]
    return [i for i, r in enumerate(val_recs) if any(t in r["text"] for t in long_train)]


def split_by_document(records: list[dict], test_ratio: float, seed: int,
                      stratify_key: str = "risk_level") -> tuple[list[dict], list[dict]]:
    """학습/검증을 **문서 단위로** 나누고, 남은 텍스트 누수까지 제거한다.

    이 데이터에는 누수 경로가 세 개 있고 하나씩 막아야 한다:

    1. **증강 쌍** — 조항 1개가 레코드 2개(evidence_span, 원문)가 되는데 원문이
       evidence_span을 부분 문자열로 담는다 → 문서 단위 묶기로 해결
    2. **형제 조항** — `chunk_id`가 `source:문서ID:순번`이라 한 문서에서 여러 조항이 나오고,
       문서 내 라벨이 전부 같은 문서가 83.4%다. 갈라지면 모델이 문서를 식별해 맞힐 수 있다
       → 문서 단위 묶기로 해결
    3. **문서 간 텍스트 중복** — 표준계약서들이 같은 조항 문구를 공유한다. 전체 1,388건 중
       중복이 769건(55.4%), 한 문구가 최대 49회. 문서가 안 겹쳐도 문장이 겹치므로 문서
       단위 분할로는 **못 막는다**(실측: 검증 260건 중 135건이 학습에 동일 텍스트 보유)
       → 중복 제거 + 잔여분 이동으로 해결

    중복 제거는 라벨을 바꾸지 않는다(동일 텍스트에 다른 라벨이 붙은 충돌 0건 확인).
    다만 **클래스 균형은 바뀐다** — 중복이 Low를 과대표집하고 있었다:
    Low 848/High 368/Medium 172 → Low 358/High 318/Medium 105. 중복은 새 정보를 주지
    않으면서 다수 클래스만 부풀리므로 제거가 맞다.
    """
    # (3) 문서 간 중복 제거 — 같은 텍스트는 한 번만 남긴다
    unique: dict[str, dict] = {}
    for r in records:
        unique.setdefault(r["text"].strip(), r)
    deduped = list(unique.values())
    if len(deduped) != len(records):
        logger.info(f"  텍스트 중복 제거: {len(records)} → {len(deduped)}건 "
                    f"(문서 간 공유 문구 제거 — 남겨두면 검증 세트로 새어 들어간다)")

    # (1)(2) 문서 단위 분할. 대표 라벨은 문서 내 최빈값(형제 조항 라벨이 다를 수 있음)
    groups = sorted({r["group"] for r in deduped})
    per_group: dict[str, list[str]] = {}
    for r in deduped:
        per_group.setdefault(r["group"], []).append(str(r.get(stratify_key)))
    group_label = {g: Counter(v).most_common(1)[0][0] for g, v in per_group.items()}

    train_g, val_g = train_test_split(
        groups, test_size=test_ratio, random_state=seed,
        stratify=[group_label[g] for g in groups],
    )
    train_g, val_g = set(train_g), set(val_g)
    train_recs = [r for r in deduped if r["group"] in train_g]
    val_recs   = [r for r in deduped if r["group"] in val_g]

    # 잔여 부분 포함(문서는 달라도 보일러플레이트 조각이 겹치는 경우)은 검증에서 학습으로
    # 옮긴다. 옮긴 레코드가 새로운 학습 문장이 되어 또 걸릴 수 있으므로 수렴할 때까지 반복.
    moved = 0
    for _ in range(5):
        train_texts = {r["text"].strip() for r in train_recs}
        leaking = _count_contained(val_recs, train_texts)
        if not leaking:
            break
        moved += len(leaking)
        leak_set = set(leaking)
        train_recs += [r for i, r in enumerate(val_recs) if i in leak_set]
        val_recs = [r for i, r in enumerate(val_recs) if i not in leak_set]
    if moved:
        logger.info(f"  잔여 텍스트 누수 {moved}건을 검증→학습으로 이동(문서 간 보일러플레이트)")

    logger.info(f"  문서 {len(groups)}개를 {1 - test_ratio:.0%}:{test_ratio:.0%}로 분할(문서 단위)")
    logger.info(f"    학습 {len(train_recs)}건/{len(train_g)}문서 | 검증 {len(val_recs)}건/{len(val_g)}문서")
    # 라벨 분포는 층화에 쓴 키로 찍는다 — 조 multi-label 경로에는 `risk_level`이 없다.
    logger.info(f"    학습 라벨 {Counter(str(r.get(stratify_key)) for r in train_recs).most_common()}")
    logger.info(f"    검증 라벨 {Counter(str(r.get(stratify_key)) for r in val_recs).most_common()}")

    # --- 누수 검증: 학습 로그에 항상 남긴다. 분할 로직을 누가 건드려도 즉시 드러나게 ---
    overlap = len(train_g & val_g)
    train_texts = {r["text"].strip() for r in train_recs}
    exact = sum(1 for r in val_recs if r["text"].strip() in train_texts)
    contained = len(_count_contained(val_recs, train_texts))
    level = logger.warning if (overlap or exact or contained) else logger.info
    level(f"    누수 점검 — 문서 교집합 {overlap} / 동일 텍스트 {exact} / 부분 포함 {contained} "
          f"(셋 다 0이어야 정상)")
    return train_recs, val_recs
