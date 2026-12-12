# core/experiments/analysis/paper_tables.py
"""논문 표 3~7과 하류 결과를 results/json의 집계 파일에서 CSV로 만든다. API 0, GPU 0.

    python -m core.experiments.analysis.paper_tables            # results/json -> results/csv (CPU만)
    python -m core.experiments.analysis.paper_tables --cost     # 4.4절 올바른 라벨 손실 집계(원본 행 필요, data/ 읽기)

results/json에는 집계 값만 있고 조항 문장·라벨 단위 출력은 없다.
"""

import argparse
import csv
import json

from util.util import PROJECT_ROOT, load_jsonl

RES = PROJECT_ROOT / "results"
JSON = RES / "json"
CSV = RES / "csv"


def _j(name: str) -> dict:
    return json.loads((JSON / name).read_text(encoding="utf-8"))


def load_numbers() -> dict:
    """표와 그림이 쓰는 값을 한 곳에서 읽는다."""
    ai, un = _j("fbcheck_aihub.json"), _j("fbcheck_unfair_tos.json")
    ex, mu = _j("majority_baseline_excl_err.json"), _j("majority_baseline_unfair.json")
    rc, ds = _j("recall_check.json"), _j("aihub_eval_seeds20_balanced.json")
    kr, kp = _j("kftc_result.json"), _j("kftc_post_analysis.json")
    k1 = kp["B1_기준_B2"]["제6조제외"]["조항단위_B2"]["B1-B2"]
    return {
        "aihub": ai, "unfair": un, "excl": ex, "maj_unfair": mu, "recall": rc, "down": ds, "kftc": kr,
        "k1": {"aihub": ai["★_main_kept_vs_random"]["gain_pp"], "unfair": un["★_P1_stratified"]["gain_pp"],
               "unfair_ci": un["bootstrap_ci95_pp_sentence_level"], "kftc": k1["diff_pp"], "kftc_ci": k1["ci95_pp"]},
        "k2": {"aihub": ex["primary"]["delta_gain_FB_minus_M2_pp"], "aihub_ci": ex["primary"]["ci95"],
               "unfair": mu["primary"]["delta_gain_FB_minus_M2_pp"], "unfair_ci": mu["primary"]["ci95"]},
        "k3": {"aihub": rc["primary"]["주_P2_minus_P1_error_pp"], "aihub_ci": rc["primary"]["주_ci95_pp"]},
    }


def _w(name: str, header: list, rows: list) -> None:
    CSV.mkdir(parents=True, exist_ok=True)
    with open(CSV / name, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def _ci(c) -> str:
    return f"[{c[0]:+.2f}, {c[1]:+.2f}]"


def write_tables() -> None:
    n = load_numbers()
    ai, un = n["aihub"], n["unfair"]
    # 표 3: 판정 분포 (파싱 실패는 제외한 판정 대상 기준)
    a_err, u_err = ai["n"]["errors"], un["n"]["errors"]
    a_n, u_n = ai["n"]["total"] - a_err, un["n"]["records"] - u_err
    a_noise, u_noise = a_n - ai["n"]["clean"], u_n - un["n"]["clean"]
    ar, ur = ai["③_noise_reasons"], un["noise_reasons"]
    rows = [["평가 대상", a_n, u_n], ["CLEAN", ai["n"]["clean"], un["n"]["clean"]], ["NOISE", a_noise, u_noise]]
    for lab, key in [("라벨 불일치", "label_mismatch"), ("조항 불일치", "article_mismatch"), ("근거 미확인", "snippet_not_found")]:
        rows.append([lab, ar[key], ur[key]])
    rows.append(["파싱 실패(제외)", a_err, u_err])
    _w("table3_verdicts.csv", ["", "AI Hub", "UNFAIR-ToS"], rows)

    # 표 4: 기준선 대비 이득 (%p)
    k1, k2, k3 = n["k1"], n["k2"], n["k3"]
    _w("table4_gains.csv", ["", "AI Hub", "UNFAIR-ToS", "KFTC decisions"], [
        ["K1 같은 수 무작위", f"{k1['aihub']:+.2f}", f"{k1['unfair']:+.2f} {_ci(k1['unfair_ci'])}", f"{k1['kftc']:+.2f} {_ci(k1['kftc_ci'])}"],
        ["K2 모델 다수결(M2)", f"{k2['aihub']:+.2f} {_ci(k2['aihub_ci'])}", f"{k2['unfair']:+.2f} {_ci(k2['unfair_ci'])}", "-"],
        ["K3 누락 검사(오류율 변화, 음수가 개선)", f"{k3['aihub']:+.2f} {_ci(k3['aihub_ci'])}", "-", "-"],
    ])

    # 표 5: 필터 규칙별 이득과 올바른 라벨 손상 (AI Hub는 파싱 실패 제외 5,129건. FB-Check 이득은 K1과 같은 값)
    ex, mu = n["excl"]["rules"], n["maj_unfair"]["rules"]
    rows = []
    for lab, key in [("FB-Check", "FB-Check"), ("M1", "M1_a>=4"), ("M2", "M2_top_a")]:
        g_ai = k1["aihub"] if key == "FB-Check" else ex[key]["gain_pp_perm"]
        rows.append([lab, ex[key]["n_keep"], f"{g_ai:+.2f}", ex[key]["correct_label_harm_pct"],
                     mu[key]["n_keep"], f"{mu[key]['gain_pp_perm']:+.2f}", mu[key]["correct_label_harm_pct"]])
    _w("table5_rules.csv", ["규칙", "AI Hub 남김", "AI Hub 이득", "AI Hub 손상%", "UNFAIR-ToS 남김", "UNFAIR-ToS 이득", "UNFAIR-ToS 손상%"], rows)

    # 표 6: 필터링 비용
    fc = _j("filter_cost.json")
    kb = n["kftc"]["제6조제외"]["conditions"]
    tu = un["tradeoff_violations_only"]
    _w("table6_cost.csv", ["지표", "평가 대상", "값"], [
        ["올바른 라벨 제거(%)", f"AI Hub 위반 행 중 정답과 일치한 라벨 ({fc['aihub_violation_correct']})", fc["aihub_violation_removed_pct"]],
        ["올바른 라벨 제거(%)", f"AI Hub 전체 {n['excl']['n']}건", n["excl"]["rules"]["FB-Check"]["correct_label_harm_pct"]],
        ["라벨 F1: 전체 → CLEAN만", "UNFAIR-ToS 위반 문장", f"{tu['no_filter_f1_pp']:.2f} → {tu['filter_as_empty_f1_pp']:.2f}"],
        ["라벨 F1: 전체 → CLEAN만", "KFTC decisions (255)", f"{kb['B0']['f1']:.1f} → {kb['B1']['f1']:.1f}"],
    ])

    # 하류 학습 (AI Hub 평가 5,150건, 20시드): FB-Check - 무작위 유지
    d = n["down"]["balanced_D_minus_B"]
    _w("downstream_balanced.csv", ["지표", "차이(%p)", "95% CI", "판정"],
       [[k, v["diff_pp"], f"[{v['ci95_pp'][0]}, {v['ci95_pp'][1]}]", v["verdict"]] for k, v in d.items()])
    # 사후 분석과 GPT 데이터의 누락 검사 (본문 4.3절)
    gs, rg = _j("aihub_grade_strat.json"), _j("recall_check_gpt.json")
    _w("posthoc_and_gpt_recall.csv", ["항목", "값", "비고"], [
        ["위험 등급 층화 무작위 대비 이득(%p)", gs["result"]["gain_pp"], "사후·탐색, AI Hub"],
        ["'High만 남김' F1", gs["strata"]["High"]["f1_stratum_mean_pp"], f"High {gs['strata']['High']['n_labeled']}건 전부, FB-Check F1 {gs['result']['f1_kept_pp']}"],
        ["GPT 데이터 오류율 P1 → P2(%)", f"{rg['P1_fbcheck']['error_pp']} → {rg['P2_plus_recall_check']['error_pp']}", rg["verdict"]],
    ])
    print("tables:", sorted(p.name for p in CSV.glob("table*.csv")) + ["downstream_balanced.csv"])


def write_cost() -> None:
    """4.4절: AI Hub 위반 행 중 정답과 일치한 라벨이 NOISE로 제외된 수, 조항별 집계. 원본 라벨 파일은 읽기만 한다."""
    raw = PROJECT_ROOT / "data/eval/label/fbcheck_aihub_raw.jsonl"
    rows = [r for r in load_jsonl(raw) if r["status"] != "ERROR" and r["label"] == 1]
    cor = [r for r in rows if set(r["forward"]) == set(r["ref"])]
    rem = sum(r["status"] == "NOISE" for r in cor)
    JSON.mkdir(parents=True, exist_ok=True)
    (JSON / "filter_cost.json").write_text(json.dumps(
        {"aihub_violation_correct": len(cor), "aihub_violation_removed": rem,
         "aihub_violation_removed_pct": round(rem / len(cor) * 100, 1)}, ensure_ascii=False, indent=1), encoding="utf-8")
    arts = sorted({a for r in rows for a in r["ref"]}, key=lambda s: int(s[1:-1]))
    out = []
    for a in arts:  # 여러 조항을 인용한 행은 각 조항에 따로 센다(합계가 위의 값보다 크다)
        c = [r for r in cor if a in r["ref"]]
        k = sum(r["status"] == "NOISE" for r in c)
        out.append([a, len(c), k, round(k / len(c) * 100, 1) if c else ""])
    _w("table7_by_article.csv", ["조항", "올바른 라벨", "제거된 올바른 라벨", "제거율%"], out)
    print("correct", len(cor), "removed", rem)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cost", action="store_true")
    a = ap.parse_args()
    write_cost() if a.cost else write_tables()
