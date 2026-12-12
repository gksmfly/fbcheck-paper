# eval/analysis/aihub_grade_strat.py
"""AI Hub FB-Check '등급 층화 무작위 대비 +2.9%p'(§7-14 사후 대조) 재계산 — 사후·탐색 분석, 사전 등록 아님 (GPU 0 · API 0 · 학습 0)

원자료 `fbcheck_aihub_raw.jsonl`은 읽기만 한다. 추정량은 `fbcheck_unfair_tos.stratified_gain`(§7-28)을 그대로 쓰고
층만 forward 위험 등급(`f_label`)으로 바꾼다. 시드는 42 하나만 쓴다(탐색 금지). 원 계산 코드는 저장소에 없어 정의는 보고서 표기("등급별로 같은 수")에서 복원했다.

    python -m core.experiments.analysis.aihub_grade_strat
"""

import hashlib

import numpy as np

from util.util import PROJECT_ROOT, load_jsonl, load_logger, save_json
from core.experiments.label.fbcheck_unfair_tos import _f1, stratified_gain

logger = load_logger("aihub_grade_strat.log")
RAW = PROJECT_ROOT / "data/eval/label/fbcheck_aihub_raw.jsonl"
OUT = PROJECT_ROOT / "data/eval/analysis/aihub_grade_strat.json"
SEED = 42


def run() -> dict:
    rows = load_jsonl(RAW)
    rng = np.random.default_rng(SEED)
    has = np.array([bool(r["forward"]) for r in rows])
    sc = np.array([_f1(set(r["forward"]), set(r["ref"])) for r in rows])
    keep = np.array([r["status"] == "CLEAN" for r in rows])
    grade = np.array([r["f_label"] for r in rows])
    res = stratified_gain(sc, has, keep, grade, rng)           # 기록 값: 시드 42의 첫 10,000회
    # p 정밀도 점검: 같은 rng를 이어서 쓴 20×10,000 = 200,000회(시드 추가 없음). 10,000회 p의 몬테카를로 표준오차 ≈ sqrt(p(1-p)/10000)
    ps = [res["perm_p_one_sided"]] + [stratified_gain(sc, has, keep, grade, rng)["perm_p_one_sided"] for _ in range(19)]
    p_all = float(np.mean(ps))
    p_check = {"p_first_10000": res["perm_p_one_sided"], "p_200000": round(p_all, 5), "p_range_over_20_blocks": [min(ps), max(ps)],
               "mc_se_of_10000_draw_p": round(float(np.sqrt(p_all * (1 - p_all) / 10_000)), 5), "reported_before": 0.0006}
    strata = {g: {"n_labeled": int((has & (grade == g)).sum()), "n_kept": int((has & keep & (grade == g)).sum()),
                  "f1_kept_pp": round(float(sc[has & keep & (grade == g)].mean()) * 100, 2) if (has & keep & (grade == g)).any() else None,
                  "f1_stratum_mean_pp": round(float(sc[has & (grade == g)].mean()) * 100, 2)} for g in ("High", "Medium", "Low")}
    rep = {"status": "사후·탐색 분석(사전 등록 아님). 원 계산 코드 부재 → 정의 복원본",
           "definition": "층 = forward 위험 등급(f_label), 점수 대상 = forward 비어 있지 않은 레코드, 층마다 CLEAN 개수만큼 무작위로 남김(10,000회), 추정량은 §7-28 stratified_gain",
           "seed": SEED, "raw_sha256": hashlib.sha256(RAW.read_bytes()).hexdigest(), "n_rows": len(rows),
           "p_precision_check": p_check, "aggregation": "점수 = 레코드별 조 집합 F1(forward 비어 있으면 점수화 제외), 층 내 평균 F1을 남긴 수로 가중, 단측(무작위 ≥ 남긴 라벨) 순열 p", "missing_handling": "forward가 빈 레코드는 모집단·점수 모두에서 제외, ERROR 21건은 forward가 비어 자동 제외", "n_error_rows": sum(r["status"] == "ERROR" for r in rows), "result": res, "strata": strata,
           "reported_before": {"f1_kept_pp": 39.2, "f1_random_pp": 36.3, "gain_pp": 2.9, "perm_p": 0.0006}}
    save_json(rep, OUT)
    logger.info(rep)
    return rep


if __name__ == "__main__":
    print(run())
