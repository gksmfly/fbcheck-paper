# eval/label/majority_baseline.py
"""실험 M — 다수결 필터 대 FB-Check (사전 등록: eval/prereg_fbcheck_baselines.md §2, 2026-11-28, API 0, GPU 0)

    .venv/bin/python -m core.experiments.label.majority_baseline
"""

import json
import os

import numpy as np

from util.util import PROJECT_ROOT, load_jsonl, load_logger, save_json
from core.experiments.label.label_ablation import random_keep_baseline

logger = load_logger("majority_baseline.log")

DATA = PROJECT_ROOT / "data"
LABEL_DIR = DATA / "eval/label"
FB_RAW = LABEL_DIR / "fbcheck_aihub_raw.jsonl"
VOTER_DIR = LABEL_DIR / "e9_raw_aihub"
OUT = LABEL_DIR / os.environ.get("MAJORITY_OUT", "majority_baseline.json")

VOTERS = ["gemma3-12b", "gemma3-4b", "qwen2.5-vl-3b", "qwen2.5-vl-7b", "qwen3-vl-4b", "qwen3-vl-8b"]
N_KEEP = 3520          # FB-Check CLEAN 개수(사전 등록)
BOOT_N = 10_000
PERM_N = 2_000
SEED = 42
TIE_SEED = 20261128
MAJ = 4                # 6명 중 과반
MDE_TARGET = 2.0


def _f1(pred: set, ref: set) -> float:
    if not pred:
        return 0.0
    i = len(pred & ref)
    return 2 * i / (len(pred) + len(ref)) if (pred or ref) else 1.0


def main() -> None:
    fb = {r["key"]: r for r in load_jsonl(FB_RAW)}
    keys = list(fb)
    voters = {}
    for v in VOTERS:
        voters[v] = {r["chunk_id"]: r for r in load_jsonl(VOTER_DIR / f"{v}.jsonl")}
        assert set(voters[v]) == set(fb), v

    n = len(keys)
    tgt = [set(fb[k]["forward"]) for k in keys]
    ref = [set(fb[k]["ref"]) for k in keys]
    label = np.array([fb[k]["label"] for k in keys])
    group = np.array([k.split("#")[0] for k in keys])
    f1 = np.array([_f1(t, r) for t, r in zip(tgt, ref)])
    has = np.array([bool(t) for t in tgt])
    correct = np.array([(t == r) if lab == 1 else (not t) for t, r, lab in zip(tgt, ref, label)])

    a = np.zeros(n, int)
    jac = np.zeros(n)
    for v in VOTERS:
        for i, k in enumerate(keys):
            r = voters[v][k]
            if r.get("parse_error"):
                continue                      # 불일치로 센다
            vs = set(r["forward_articles"])
            a[i] += int(vs == tgt[i])
            u = vs | tgt[i]
            jac[i] += (len(vs & tgt[i]) / len(u)) if u else 1.0
    jac /= len(VOTERS)

    keep_fb = np.array([fb[k]["status"] == "CLEAN" for k in keys])
    assert int(keep_fb.sum()) == N_KEEP, int(keep_fb.sum())
    rng = np.random.default_rng(SEED)
    tie = np.random.default_rng(TIE_SEED).permutation(n)

    def topk(score):
        order = np.lexsort((tie, -score))
        m = np.zeros(n, bool)
        m[order[:N_KEEP]] = True
        return m

    rules = {"FB-Check": keep_fb, "M1_a>=4": a >= MAJ, "M2_top_a": topk(a.astype(float)), "M3_top_jaccard": topk(jac)}

    gu, inv = np.unique(group, return_inverse=True)
    G = len(gu)

    def pg(x):
        return np.bincount(inv, weights=x, minlength=G)

    base_num, base_den = pg(f1 * has), pg(has.astype(float))   # 무작위 유지 기대값: 전체 평균 F1(예측 있는 행)

    def gain_parts(keep):
        return pg(f1 * (keep & has)), pg((keep & has).astype(float))

    def gain(parts, pick=None):
        ks, kc = parts
        if pick is None:
            pick = np.arange(G)
        bn, bd = base_num[pick].sum(), base_den[pick].sum()
        return (ks[pick].sum() / kc[pick].sum() - bn / bd) * 100

    res = {"rule": "eval/prereg_fbcheck_baselines.md §2", "n": n, "files": G, "n_keep_fb": N_KEEP,
           "voters": VOTERS, "a_distribution": {str(i): int((a == i).sum()) for i in range(7)},
           "rules": {}}
    parts = {k: gain_parts(m) for k, m in rules.items()}
    for name, m in rules.items():
        rb = random_keep_baseline(f1, has, m, rng, PERM_N)
        wrong = int((~correct).sum())
        harm = float((~m & correct).sum()) / max(1, int(correct.sum())) * 100
        res["rules"][name] = {
            "n_keep": int(m.sum()), "keep_frac": round(float(m.mean()), 4),
            "gain_pp_perm": round(rb["diff_pp"], 2), "gain_pp_approx": round(float(gain(parts[name])), 2),
            "perm_p": rb["perm_p"], "mean_f1_kept": round(float(f1[m & has].mean()), 4),
            "correct_label_harm_pct": round(harm, 1), "wrong_kept_pct": round(float((m & ~correct).sum()) / max(1, wrong) * 100, 1),
            "keep_frac_violation": round(float(m[label == 1].mean()), 3), "keep_frac_normal": round(float(m[label == 0].mean()), 3)}

    # 주 비교: FB-Check - M2 (둘 다 3,520개)
    d_point = gain(parts["FB-Check"]) - gain(parts["M2_top_a"])
    dg = np.empty(BOOT_N)
    for b in range(BOOT_N):
        pick = rng.integers(0, G, G)
        dg[b] = gain(parts["FB-Check"], pick) - gain(parts["M2_top_a"], pick)
    ci = [float(np.percentile(dg, 2.5)), float(np.percentile(dg, 97.5))]
    # MDE80: 3,520개 무작위 유지의 평균 F1 SD x 2.8
    boots = np.empty(PERM_N)
    for i in range(PERM_N):
        m = np.zeros(n, bool)
        m[rng.choice(n, N_KEEP, replace=False)] = True
        boots[i] = f1[m & has].mean()
    mde80 = float(boots.std() * 2.8 * 100)
    if mde80 > MDE_TARGET:
        verdict = "판정 불가(MDE80 > 2.0%p)"
    elif ci[0] > 0:
        verdict = "FB-Check가 다수결 M2보다 낫다"
    elif ci[0] >= -MDE_TARGET and ci[1] <= MDE_TARGET:
        verdict = "동등(±2.0%p 안)"
    else:
        verdict = "미판정"
    # 보고만: M2 - M1 크기 차이는 의미 없으므로 생략. 같은 방식으로 FB-Check - M3
    d3 = gain(parts["FB-Check"]) - gain(parts["M3_top_jaccard"])
    res["primary"] = {"delta_gain_FB_minus_M2_pp": round(float(d_point), 2), "ci95": [round(x, 2) for x in ci],
                      "mde80_pp": round(mde80, 2), "verdict": verdict,
                      "report_only_FB_minus_M3_pp": round(float(d3), 2)}
    save_json(res, OUT)
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
