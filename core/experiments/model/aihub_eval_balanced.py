# eval/model/aihub_eval_balanced.py
"""하류 평가셋을 FB-Check 평가(표 1)와 같은 AI Hub 5,150건으로 통일해 D − B를 다시 계산한다
(사전 등록: eval/prereg_downstream_balanced.md, 2026-12-10, 학습·API 0, 저장된 예측 캐시만 사용)

평가셋: core.experiments.label.fbcheck_aihub.population() = 위반 2,575 + 공정 2,575(6,097 중 무작위, 1,500자 이하).
        예측 캐시(aihub_cache)는 전체 평가셋 8,672건 기준이므로 population()에 해당하는 행만 골라 쓴다.
계산:   core.experiments.model.aihub_eval.main()과 같은 지표·같은 군집 부트스트랩(1,000회, 시드 42)·같은 CI 공식. 지표 코드는 가져다 쓴다.

    .venv/bin/python -m core.experiments.model.aihub_eval_balanced
"""

import numpy as np

from util.util import PROJECT_ROOT, load_logger, save_json
from core.experiments.label.fbcheck_aihub import population
from core.experiments.model.aihub_eval import CACHE, MODES, metrics, testset

logger = load_logger("aihub_eval_balanced.log")
OUT = PROJECT_ROOT / "data/eval/model/aihub_eval_seeds20_balanced.json"
N_BOOT = 1000
SEEDS = MODES["seeds20"]["seeds"]
ARMS = ["D", "B"]


def balanced_idx(items: list[dict]) -> np.ndarray:
    """population()의 각 행을 testset() 인덱스로 되돌린다 (같은 키가 여럿이면 앞에서부터 하나씩)."""
    pos: dict[tuple, list[int]] = {}
    for i, it in enumerate(items):
        pos.setdefault((it["group"], it["text"], it["label"]), []).append(i)
    out = []
    for r in population():
        out.append(pos[(r["group"], r["text"], r["label"])].pop(0))
    return np.array(sorted(out))


def run(items: list[dict], keep_idx: np.ndarray, probs: dict) -> tuple[dict, dict]:
    per = {k: metrics(P, thr, items, keep_idx) for k, (P, thr) in probs.items()}
    keys = list(next(iter(per.values())))
    arms = {}
    for a in ARMS:
        ms = [per[k] for k in per if k[0] == a]
        arms[a] = {m: {"mean": float(np.mean([x[m] for x in ms])), "seeds": [float(x[m]) for x in ms]} for m in keys}
    gidx: dict[str, list[int]] = {}
    for i in keep_idx:
        gidx.setdefault(items[i]["group"], []).append(int(i))
    groups = [np.array(v) for v in gidx.values()]
    rng = np.random.default_rng(42)
    boots = {a: {m: [] for m in keys} for a in ARMS}
    for _ in range(N_BOOT):
        idx = np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))])
        for a in ARMS:
            ms = [metrics(P, thr, items, idx) for (aa, _), (P, thr) in probs.items() if aa == a]
            for m in keys:
                boots[a][m].append(np.mean([x[m] for x in ms]))
    row = {}
    for m in keys:
        d = np.array(boots["D"][m]) - np.array(boots["B"][m])
        sx = np.var(arms["D"][m]["seeds"], ddof=1) / len(arms["D"][m]["seeds"])
        sy = np.var(arms["B"][m]["seeds"], ddof=1) / len(arms["B"][m]["seeds"])
        se = float(np.sqrt(d.var() + sx + sy))
        pt = arms["D"][m]["mean"] - arms["B"][m]["mean"]
        lo, hi = pt - 1.96 * se, pt + 1.96 * se
        lower_better = m.endswith("fpr") or m.startswith("fpr")
        v = "미판정" if lo <= 0 <= hi else ("D 우위" if (lo > 0) != lower_better else "B 우위")
        row[m] = {"D": round(arms["D"][m]["mean"], 4), "B": round(arms["B"][m]["mean"], 4),
                  "diff_pp": round(pt * 100, 2), "ci95_pp": [round(lo * 100, 2), round(hi * 100, 2)], "verdict": v}
    n = {"pos": int(sum(items[i]["label"] for i in keep_idx)), "neg": int(sum(1 - items[i]["label"] for i in keep_idx)),
         "files": len(groups)}
    return row, n


def main() -> None:
    items = testset()
    probs = {}
    for a in ARMS:
        for s in SEEDS:
            f = CACHE / f"{a}_s{s}.npz"
            z = np.load(f)
            probs[(a, s)] = (z["P"], z["thr"])
    logger.info(f"캐시 {len(probs)}개 · 전체 평가셋 {len(items)}건")
    keep = balanced_idx(items)
    full = np.arange(len(items))
    row, n = run(items, keep, probs)
    # 검증: 같은 코드로 전체 8,672건을 돌리면 저장된 결과(aihub_eval_seeds20.json)가 재현되는가
    import json
    saved = json.loads((PROJECT_ROOT / "data/eval/model/aihub_eval_seeds20.json").read_text(encoding="utf-8"))["primary"]["D-B"]
    row_full, n_full = run(items, full, probs)
    check = {m: {"recomputed_pp": row_full[m]["diff_pp"], "saved_pp": saved[m]["diff_pp"],
                 "recomputed_ci": row_full[m]["ci95_pp"], "saved_ci": saved[m]["ci95_pp"]} for m in row_full}
    rep = {"rule": "eval/prereg_downstream_balanced.md", "seeds": SEEDS, "n_balanced": n, "balanced_D_minus_B": row,
           "n_full": n_full, "check_full_vs_saved": check}
    save_json(rep, OUT)
    logger.info(f"균형 평가셋 n = {n}")
    for m, v in row.items():
        logger.info(f"  {m:<14} D {v['D']:.4f} B {v['B']:.4f} diff {v['diff_pp']:+.2f} {v['ci95_pp']} {v['verdict']}")
    logger.info("전체 8,672건 재계산 대 저장값:")
    for m, v in check.items():
        logger.info(f"  {m:<14} {v['recomputed_pp']:+.2f} {v['recomputed_ci']} vs 저장 {v['saved_pp']:+.2f} {v['saved_ci']}")


if __name__ == "__main__":
    main()
