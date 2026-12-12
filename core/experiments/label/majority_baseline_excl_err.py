# core/experiments/label/majority_baseline_excl_err.py
"""AI Hub 다수결 비교를 파싱 실패(ERROR) 행을 뺀 5,129건으로 다시 계산한다. API 0, GPU 0.

majority_baseline.py(사전 등록, 5,150건)와 같은 논리·같은 시드를 쓰고 모집단만 다르다. 논문의 AI Hub 값(표 4의 K2, 표 5, 표 6)은 이 파일의 결과다.
저장된 5,150건 결과는 그대로 둔다(해시 고정).

    python -m core.experiments.label.majority_baseline_excl_err
출력: data/eval/label/majority_baseline_excl_err.json (집계만, 문장 텍스트 없음)
"""

import numpy as np

from core.experiments.label.label_ablation import random_keep_baseline
from core.experiments.label.majority_baseline import BOOT_N, FB_RAW, MAJ, PERM_N, SEED, TIE_SEED, VOTER_DIR, VOTERS, _f1
from util.util import PROJECT_ROOT, load_jsonl, load_logger, save_json

logger = load_logger("majority_baseline_excl_err.log")
OUT = PROJECT_ROOT / "data/eval/label/majority_baseline_excl_err.json"


def main() -> None:
    fb_all = {r["key"]: r for r in load_jsonl(FB_RAW)}
    fb = {k: r for k, r in fb_all.items() if r["status"] != "ERROR"}
    keys = list(fb)
    n = len(keys)
    voters = {v: {r["chunk_id"]: r for r in load_jsonl(VOTER_DIR / f"{v}.jsonl")} for v in VOTERS}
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
                continue
            vs = set(r["forward_articles"])
            a[i] += int(vs == tgt[i])
            u = vs | tgt[i]
            jac[i] += (len(vs & tgt[i]) / len(u)) if u else 1.0
    jac /= len(VOTERS)

    keep_fb = np.array([fb[k]["status"] == "CLEAN" for k in keys])
    n_keep = int(keep_fb.sum())
    rng = np.random.default_rng(SEED)
    tie = np.random.default_rng(TIE_SEED).permutation(n)

    def topk(score):
        order = np.lexsort((tie, -score))
        m = np.zeros(n, bool)
        m[order[:n_keep]] = True
        return m

    rules = {"FB-Check": keep_fb, "M1_a>=4": a >= MAJ, "M2_top_a": topk(a.astype(float)), "M3_top_jaccard": topk(jac)}
    gu, inv = np.unique(group, return_inverse=True)
    G = len(gu)

    def pg(x):
        return np.bincount(inv, weights=x, minlength=G)

    bn, bd = pg(f1 * has), pg(has.astype(float))

    def parts(keep):
        return pg(f1 * (keep & has)), pg((keep & has).astype(float))

    def gain(p, pick=None):
        ks, kc = p
        pick = np.arange(G) if pick is None else pick
        return (ks[pick].sum() / kc[pick].sum() - bn[pick].sum() / bd[pick].sum()) * 100

    P = {k: parts(m) for k, m in rules.items()}
    out_rules = {}
    for name, m in rules.items():
        rb = random_keep_baseline(f1, has, m, rng, PERM_N)
        harm = float((~m & correct).sum()) / int(correct.sum()) * 100
        out_rules[name] = {"n_keep": int(m.sum()), "gain_pp_perm": round(float(rb["diff_pp"]), 2),
                           "gain_pp_group": round(float(gain(P[name])), 2), "correct_label_harm_pct": round(harm, 1)}
        logger.info(f"{name:16s} keep {int(m.sum()):5d} gain_perm {rb['diff_pp']:+.2f} harm {harm:.1f}%")

    d = gain(P["FB-Check"]) - gain(P["M2_top_a"])
    dg = np.empty(BOOT_N)
    for b in range(BOOT_N):
        pick = rng.integers(0, G, G)
        dg[b] = gain(P["FB-Check"], pick) - gain(P["M2_top_a"], pick)
    ci = [round(float(np.percentile(dg, 2.5)), 2), round(float(np.percentile(dg, 97.5)), 2)]
    rep = {"rule": "majority_baseline.py와 같은 로직, 파싱 실패(ERROR) 제외", "n": n, "n_excluded_error": len(fb_all) - n,
           "n_keep_fb": n_keep, "rules": out_rules,
           "primary": {"delta_gain_FB_minus_M2_pp": round(float(d), 2), "ci95": ci, "ci_unit": "문서 군집 부트스트랩"}}
    save_json(rep, OUT)
    logger.info(f"K2 FB-Check - M2: {d:+.2f} 95% CI {ci}")


if __name__ == "__main__":
    main()
