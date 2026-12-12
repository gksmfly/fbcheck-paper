# eval/label/majority_baseline_unfair.py
"""UNFAIR-ToS에서 다수결 필터 대 FB-Check (사전 등록: eval/prereg_unfair_majority.md, API 0, GPU 0)

.venv/bin/python -m core.experiments.label.majority_baseline_unfair
"""

import json

import numpy as np

from util.util import PROJECT_ROOT, load_jsonl, load_logger, save_json
from core.experiments.label.fbcheck_unfair_tos import RAW, stratified_gain
from core.experiments.label.label_ablation import random_keep_baseline

logger = load_logger("majority_baseline_unfair.log")

LABEL_DIR = PROJECT_ROOT / "data/eval/label"
VOTER_DIR = LABEL_DIR / "e9_raw_unfair"
OUT = LABEL_DIR / "majority_baseline_unfair.json"

VOTERS = ["gemma3-12b", "gemma3-4b", "qwen2.5-vl-3b", "qwen2.5-vl-7b", "qwen3-vl-4b", "qwen3-vl-8b"]
N_KEEP = 1806  # FB-Check CLEAN 개수(사전 등록)
BOOT_N = 10_000
PERM_N = 2_000
SEED = 42
TIE_SEED = 20261207
MAJ = 4  # 6명 중 과반
MDE_TARGET = 1.5


def _f1(pred: set, ref: set) -> float:
    if not pred:
        return 0.0
    return 2 * len(pred & ref) / (len(pred) + len(ref))


def main() -> None:
    rows = [r for r in load_jsonl(RAW) if r["status"] != "ERROR"]
    assert len(rows) == 2040, len(rows)
    ids = [r["id"] for r in rows]
    voters = {}
    for v in VOTERS:
        voters[v] = {r["id"]: r for r in load_jsonl(VOTER_DIR / f"{v}.jsonl")}
        assert set(ids) <= set(voters[v]), (v, len(set(ids) - set(voters[v])))

    n = len(rows)
    tgt = [set(r["forward"]) for r in rows]
    ref = [set(r["gold"]) for r in rows]
    label = np.array([r["label"] for r in rows])
    f1 = np.array([_f1(t, g) for t, g in zip(tgt, ref)])
    has = np.array([bool(t) for t in tgt])
    correct = np.array([(t == g) if lab == 1 else (not t) for t, g, lab in zip(tgt, ref, label)])
    key = np.array([",".join(sorted(r["forward"])) for r in rows])

    a = np.zeros(n, int)
    jac = np.zeros(n)
    per_voter = {}
    for v in VOTERS:
        fail = match = 0
        vf1 = []
        for i, k in enumerate(ids):
            r = voters[v][k]
            if r.get("parse_error"):
                fail += 1
                continue  # 불일치로 센다
            vs = set(r["forward"])
            same = vs == tgt[i]
            a[i] += int(same)
            match += int(same)
            u = vs | tgt[i]
            jac[i] += (len(vs & tgt[i]) / len(u)) if u else 1.0
            if vs:
                vf1.append(_f1(vs, ref[i]))
        per_voter[v] = {
            "parse_fail_pct": round(fail / n * 100, 1),
            "match_target_pct(실패는 불일치)": round(match / n * 100, 1),
            "forward_f1_labeled_pp": round(float(np.mean(vf1)) * 100, 2) if vf1 else None,
        }
    jac /= len(VOTERS)

    keep_fb = np.array([r["status"] == "CLEAN" for r in rows])
    assert int(keep_fb.sum()) == N_KEEP, int(keep_fb.sum())
    rng = np.random.default_rng(SEED)
    tie = np.random.default_rng(TIE_SEED).permutation(n)

    def topk(score):
        order = np.lexsort((tie, -score))
        m = np.zeros(n, bool)
        m[order[:N_KEEP]] = True
        return m

    rules = {"FB-Check": keep_fb, "M1_a>=4": a >= MAJ, "M2_top_a": topk(a.astype(float)), "M3_top_jaccard": topk(jac)}

    def gain_point(keep, w=None):
        ok = keep & has
        if w is None:
            return (f1[ok].mean() - f1[has].mean()) * 100
        wk, wh = w * ok, w * has
        return ((wk * f1).sum() / wk.sum() - (wh * f1).sum() / wh.sum()) * 100

    res = {
        "rule": "eval/prereg_unfair_majority.md",
        "n": n,
        "n_keep_fb": N_KEEP,
        "voters": VOTERS,
        "per_voter": per_voter,
        "a_distribution": {str(i): int((a == i).sum()) for i in range(7)},
        "rules": {},
    }
    for name, m in rules.items():
        rb = random_keep_baseline(f1, has, m, rng, PERM_N)
        wrong = int((~correct).sum())
        harm = float((~m & correct).sum()) / max(1, int(correct.sum())) * 100
        res["rules"][name] = {
            "n_keep": int(m.sum()),
            "keep_frac": round(float(m.mean()), 4),
            "gain_pp_perm": round(rb["diff_pp"], 2),
            "gain_pp_approx": round(float(gain_point(m)), 2),
            "perm_p": rb["perm_p"],
            "mean_f1_kept": round(float(f1[m & has].mean()), 4),
            "correct_label_harm_pct": round(harm, 1),
            "wrong_kept_pct": round(float((m & ~correct).sum()) / max(1, wrong) * 100, 1),
            "keep_frac_violation": round(float(m[label == 1].mean()), 3),
            "keep_frac_fair": round(float(m[label == 0].mean()), 3),
            "stratified": stratified_gain(f1, has, m, key, np.random.default_rng(SEED)),
        }

    # 주 비교: FB-Check − M2 (문장 단위 부트스트랩)
    d_point = gain_point(keep_fb) - gain_point(rules["M2_top_a"])
    d3_point = gain_point(keep_fb) - gain_point(rules["M3_top_jaccard"])
    dg, dg3, g_m2 = np.empty(BOOT_N), np.empty(BOOT_N), np.empty(BOOT_N)
    for b in range(BOOT_N):
        w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
        gf, g2, g3 = gain_point(keep_fb, w), gain_point(rules["M2_top_a"], w), gain_point(rules["M3_top_jaccard"], w)
        dg[b], dg3[b], g_m2[b] = gf - g2, gf - g3, g2
    ci = [float(np.percentile(dg, 2.5)), float(np.percentile(dg, 97.5))]
    ci3 = [float(np.percentile(dg3, 2.5)), float(np.percentile(dg3, 97.5))]
    ci_m2 = [float(np.percentile(g_m2, 2.5)), float(np.percentile(g_m2, 97.5))]

    # MDE80: 1,806개 무작위 유지 평균 F1의 SD × 2.8
    boots = np.empty(PERM_N)
    for i in range(PERM_N):
        m = np.zeros(n, bool)
        m[rng.choice(n, N_KEEP, replace=False)] = True
        boots[i] = f1[m & has].mean()
    mde80 = float(boots.std() * 2.8 * 100)
    if mde80 > MDE_TARGET:
        verdict = f"판정 불가(MDE80 > {MDE_TARGET}%p)"
    elif ci[0] > 0:
        verdict = "FB-Check가 다수결 M2보다 낫다"
    elif ci[0] >= -MDE_TARGET and ci[1] <= MDE_TARGET:
        verdict = f"동등(±{MDE_TARGET}%p 안)"
    else:
        verdict = "미판정"
    res["primary"] = {
        "delta_gain_FB_minus_M2_pp": round(float(d_point), 2),
        "ci95": [round(x, 2) for x in ci],
        "mde80_pp": round(mde80, 2),
        "mde_target_pp": MDE_TARGET,
        "verdict": verdict,
        "report_only_FB_minus_M3_pp": round(float(d3_point), 2),
        "report_only_FB_minus_M3_ci95": [round(x, 2) for x in ci3],
        "report_only_M2_gain_ci95": [round(x, 2) for x in ci_m2],
        "ci_unit": "문장 단위 부트스트랩(문서 군집 없음)",
    }
    save_json(res, OUT)
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
