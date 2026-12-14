# Pipeline

`python core/run_all.py` 는 results/json의 집계에서 표·그림만 다시 만든다(6단계, CPU). `python core/run_all.py --full` 은 1~6단계를 모두 실행한다(AI Hub 원자료, GPU, 로컬 모델 필요).

1. 1_label_fbcheck.py (LLM 라벨 생성과 FB-Check 판정, 표 3)

    ```
    1) Forward: 조항 → 위반 조항 집합 A, 위험 수준 r, 근거 구간 E  (core/fbcheck/forward_labeling.py)
    2) Backward: 근거 구간이 원문에 있는지 확인, 85% 퍼지 일치, 10자 미만은 없음 (core/fbcheck/backward_grounding.py)
    3) Verify: 근거 구간만으로 재판단 (core/fbcheck/consistency_verification.py)
    4) 판정: 근거 확인 · 위험 수준 일치 · 조항 겹침을 모두 만족하면 CLEAN, 아니면 NOISE (사유 3가지)
        - 대상: AI Hub 5,150건 (Qwen2.5-14B), UNFAIR-ToS 2,058문장 (Qwen2.5-14B)
        - 출력: data/eval/label/fbcheck_aihub*.json(l), fbcheck_unfair_tos*.json(l)
    ```

2. 2_baselines.py (비교 기준선)

    ```
    1) K1 같은 수 무작위: 1단계 분석에 포함, KFTC 255건은 요건 검증 사후 분석에서 계산
    2) K2 모델 다수결: 소형 LLM 6개 투표, M1(6개 중 4개 이상 동의) · M2(FB-Check와 같은 수)
        - majority_baseline.py: 사전 등록 5,150건
        - majority_baseline_excl_err.py: 파싱 실패 21건을 뺀 5,129건 (논문의 AI Hub 값)
        - majority_baseline_unfair.py: UNFAIR-ToS
    ```

3. 3_recall_check.py (누락 검사 K3)

    ```
    1) KoELECTRA 조항 분류기 예측(aihub_eval --mode cna)
    2) 빈 라벨 중 분류기가 위반으로 보는 것을 표시, 데이터 오류율 변화 (recall_check.py)
    ```

4. 4_filter_cost.py (필터링으로 제외된 올바른 라벨, 표 6·7)

    ```
    1) AI Hub 위반 행에서 정답과 일치한 라벨 574개 중 NOISE로 제외된 수, 조항별 집계 (paper_tables --cost)
    ```

5. 5_downstream.py (하류 학습)

    ```
    1) FB-Check CLEAN 3,352건 대 같은 수 무작위 3,352건으로 KoELECTRA 20시드씩 학습
    2) AI Hub 평가 5,150건에서 AUROC · 재현율 80%의 오경보 · 조항 단위 F1 비교
    ```

6. 6_tables_figures.py (표와 그림)

    ```
    1) data/의 집계 파일을 results/json으로 모음 (원자료가 없으면 건너뜀)
    2) results/csv: table3~7, downstream_balanced / results/figures: fig2_gain_forest (그림 1 흐름도는 손으로 그린 그림이라 포함하지 않음)
    ```
