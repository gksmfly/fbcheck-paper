# LLM 생성 법률 라벨의 신뢰성 검증과 필터링의 효과·한계

Reliability Verification of LLM-Generated Legal Labels and the Effects and Limits of Filtering

김서연1 · 김원빈2*

Author Name1 · Wonvin Kim2*

1Undergraduate Student, Department of Computer Software, Korean Bible University, Seoul, 01757 Korea

2*Assistant Professor, School of AI Convergence, Korean Bible University, Seoul, 01757 Korea

* Corresponding Author Wonvin Kim (E-mail: wkim@bible.ac.kr, Tel: +82-2-950-5494)


## 요 약

대규모 언어 모델(LLM)은 법률 텍스트에 정답 라벨을 붙이는 비용을 낮추지만, 생성된 라벨에는 오류가 섞이며 어느 라벨이 틀렸는지 알기 어렵다. 본 논문은 LLM이 생성한 약관 위반 라벨의 신뢰성을 검증하고, 검증 기반 필터링이 라벨 품질과 데이터 활용 가능성에 미치는 효과와 한계를 분석한다. 제안하는 forward–backward 일관성 검사(FB-Check)는 LLM이 라벨과 함께 낸 근거 구간을 조항 원문에서 다시 찾고, 그 구간만으로 판단을 반복하여 처음 라벨과 어긋나는 라벨을 제외한다. 한국어 약관(AI Hub), 영어 약관(UNFAIR-ToS), 공정거래위원회 의결서 255건에서 같은 수를 무작위로 남기는 방법, 모델 다수결, 누락 검사와 비교하였다. 그 결과 남긴 라벨의 정답 일치는 AI Hub에서 무작위보다 7.0%p, UNFAIR-ToS에서 2.2%p 높았고, 모델 다수결보다는 AI Hub에서만 5.2%p 높았다. 그러나 의결서 255건에서는 무작위와 구분되지 않았고, AI Hub 위반 행에서는 올바른 라벨의 56.4%도 함께 제거되었다. 검증 기반 필터링은 데이터에 따라 효과가 달라지는 선택 도구이므로, 적용 전에 손실을 함께 확인해야 한다.

키워드: 일관성 검사, 라벨 노이즈, 대규모 언어 모델, 법률 텍스트, 약관


## ABSTRACT

Large language models (LLMs) reduce the cost of labeling legal text, but generated labels contain errors. This paper verifies the reliability of LLM-generated terms-and-conditions violation labels and analyzes the effects and limits of filtering. The proposed forward–backward consistency check (FB-Check) asks the LLM for a label and evidence span, locates the span in the clause, re-judges from the span alone, and discards labels that disagree. It was compared with same-size random selection, majority vote, and a recall check on Korean terms (AI Hub), English terms (UNFAIR-ToS), and 255 Korea Fair Trade Commission decisions. Kept labels matched the ground truth better than random selection by 7.0 percentage points (pp) on AI Hub and 2.2 pp on UNFAIR-ToS, and better than majority vote on AI Hub only (5.2 pp). On the 255 decisions, however, it was indistinguishable from random, and on AI Hub it removed 56.4% of correct violation labels. Filtering is therefore data-dependent, and its losses must be checked.

Keywords: Consistency check, Label noise, Large language model, Legal text, Terms and conditions


## Ⅰ. 서  론

약관은 사업자가 다수의 소비자와 계약을 맺기 위해 미리 마련한 계약 조건이다. 소비자가 개별 조항을 협상하기 어렵기 때문에 불공정한 내용이 포함될 위험이 있으며, 이에 「약관의 규제에 관한 법률」이 불공정 약관 조항을 규율하고 있다. 약관을 자동으로 점검하여 위험한 조항을 찾아내려는 인공지능 연구가 이어지고 있으며, 이러한 점검 모델을 학습하려면 조항마다 위반 여부와 해당 법 조항을 표시한 정답 라벨이 필요하다. 그러나 법률 전문가가 라벨을 대량으로 만드는 일은 비용이 크다.

이 때문에 대규모 언어 모델(LLM)이 라벨을 대신 만드는 방법이 널리 쓰이고 있다[1]. 그러나 LLM이 만든 라벨에는 오류가 섞이며, 어느 라벨이 틀렸는지는 알기 어렵다. 라벨 오류는 분류기의 학습을 방해하므로[2], 라벨 생성 이후에 신뢰하기 어려운 라벨을 걸러 내는 단계가 필요하다. 다만 필터는 틀린 라벨과 함께 올바른 라벨도 제거할 수 있다. 따라서 필터의 효과는 남은 라벨의 품질뿐 아니라 잃는 정보까지 함께 측정해야 정확히 판단할 수 있다.

본 논문은 LLM이 생성한 약관 위반 라벨의 신뢰성을 검증하고, 검증 기반 필터링이 라벨 품질과 데이터 활용 가능성에 미치는 효과와 한계를 분석한다. 이를 위해 LLM이 라벨과 함께 낸 근거 구간을 원문에서 다시 찾고, 그 구간만으로 판단을 반복하여 처음 라벨과의 일관성을 검사하는 forward–backward 일관성 검사(FB-Check)를 제안한다. FB-Check는 정답 라벨 없이 라벨 자체의 일관성만 보므로 정답이 없는 새 데이터에도 적용할 수 있다.

제안 방법은 한국어 약관, 영어 약관, 공정거래위원회 의결서의 세 데이터에서 평가하였다. 같은 수를 무작위로 남기는 방법, 모델 다수결, 누락 검사, 기존 노이즈 탐지법과 비교하였고, 올바른 라벨의 손실과 하류 분류기에 미치는 영향까지 함께 측정하였다. 본 연구의 기여는 다음과 같다.

첫째, LLM이 생성한 법률 라벨을 근거 구간의 일관성으로 검증하는 방법(FB-Check)을 설계하고, 판정 사유를 분류하여 제시하였다.

둘째, 무작위 유지, 모델 다수결, 누락 검사, 기존 노이즈 탐지법과 데이터셋별로 비교하여 필터링의 효과가 나타나는 조건과 나타나지 않는 조건을 구분하였다.

셋째, 올바른 라벨의 손실, 데이터셋 간 차이, 하류 분류기에 미치는 영향을 한계와 함께 정량화하여, 검증 기반 필터링을 적용하기 전에 확인해야 할 사항을 제시하였다.


## Ⅱ. 관련 연구


### 2.1 LLM 기반 라벨링과 라벨 노이즈

지도 학습 기반의 분류 모델은 정답 라벨이 붙은 대량의 데이터를 필요로 하며, 법률 텍스트처럼 전문 지식이 필요한 분야에서는 사람이 라벨을 붙이는 비용이 크다. 이 비용을 낮추기 위해 대규모 언어 모델(LLM)에 라벨을 대신 생성하게 하는 연구가 활발하다. Gilardi 등[1]은 ChatGPT를 트윗과 뉴스 기사의 주석 과제에 별도의 학습 없이 적용하여, 대부분의 과제에서 크라우드 작업자보다 정확도가 높고 주석자 간 일치도도 높음을 보였다. 또한 건당 비용이 크라우드 작업보다 크게 낮아, LLM 라벨링이 비용과 품질 면에서 현실적인 대안임을 실험적으로 입증하였다. 그러나 이 연구는 영어 트윗과 뉴스 기사를 대상으로 하였으며, 전문성이 필요한 법률 텍스트에서 LLM이 만든 라벨이 얼마나 정확한지는 다루지 않았다.

한편 라벨에 오류가 섞이는 현상은 라벨 노이즈(label noise)라고 하며, 분류 성능을 저하시키는 요인으로 오래 연구되어 왔다. Frénay와 Verleysen[2]은 라벨 노이즈의 정의와 발생 원인, 노이즈 유형의 분류 체계를 정리하고, 이를 다루는 알고리즘을 노이즈에 강건한 방법, 노이즈를 제거하는 방법, 노이즈를 감수하며 학습하는 방법의 세 부류로 나누어 고찰하였다. 다만 이 서베이는 2014년에 발표되어, 생성 모델이 라벨과 근거를 함께 내는 최근의 LLM 라벨링은 다루지 않는다.

자동으로 라벨을 만드는 방법은 LLM 이전에도 있었으며, 모두 비용을 낮추는 대신 오류를 감수한다. Wang 등[3]은 GPT-3가 만든 라벨로 하류 모델을 학습하면 같은 성능을 내는 데 사람 라벨보다 50%에서 96% 적은 비용이 든다고 보고하였고, 사람 라벨과 GPT-3 라벨을 섞으면 제한된 예산에서 성능이 더 좋아짐을 보였다. Ratner 등[4]은 Snorkel에서 사용자가 라벨링 함수(labeling function)를 작성하면 각 함수의 정확도와 상관관계를 모델링하여 라벨을 만드는 약한 지도 방식을 제안하였으며, 전문가가 손으로 라벨을 붙이는 것보다 2.8배 빠르게 모델을 만들 수 있음을 보였다. 이처럼 자동 라벨링은 비용을 크게 줄이지만, 만들어진 라벨이 틀렸는지를 라벨별로 확인하는 장치는 갖추고 있지 않다.

라벨 노이즈가 모델에 미치는 영향도 보고되어 있다. Zhang 등[5]은 심층 신경망이 무작위로 바꾼 라벨까지 훈련 데이터에서 그대로 외울 수 있음을 보여, 모델이 잘못된 라벨도 구분 없이 학습할 수 있음을 지적하였다. 이에 Northcutt 등[6]은 확신 학습(confident learning)을 제안하여 모델이 예측한 확률을 바탕으로 데이터에서 라벨 오류를 찾아내고, CIFAR 데이터셋에서 일곱 가지 기존 방법보다 우수한 성능을 보였다. 그러나 이 방법은 모델의 예측 확률에 의존하므로 LLM이 낸 라벨과 그 근거 사이의 일관성은 고려하지 않는다. 이처럼 자동 라벨링의 비용 절감과 라벨 노이즈의 탐지는 각각 연구되어 왔으나, LLM이 낸 라벨을 그 근거와 함께 검증하는 방법은 충분히 다루어지지 않았다.


### 2.2 모델의 자기일관성 기반 검증

LLM은 그럴듯하지만 사실이 아닌 내용을 생성할 수 있어서, 출력을 그대로 믿기 어렵다. 이를 다루는 한 방법은 같은 질문에 대해 여러 번 답을 생성하고 그 답들이 서로 일관되는지를 신뢰도의 단서로 쓰는 것이다. Wang 등[7]은 자기일관성(self-consistency) 방법을 제안하여, 사고 과정(chain of thought)을 유도한 프롬프트로 다양한 추론 경로를 표집한 뒤 가장 일관된 최종 답을 선택하도록 하였으며, 산술과 상식 추론을 포함한 여러 벤치마크에서 정확도를 높였다. 다만 이 방법은 정답이 하나로 정해지는 추론 문제를 대상으로 하며, 답에 대한 근거가 원문에 있는지는 확인하지 않는다.

Manakul 등[8]은 SelfCheckGPT를 제안하여, 같은 LLM에서 여러 응답을 표집하고 응답들이 서로 일치하는지를 검사함으로써 환각(hallucination)을 탐지하였다. 모델이 아는 내용은 표집할 때마다 일관되게 나오고 지어낸 내용은 응답마다 달라진다는 점에 착안한 것이며, 외부 데이터베이스나 모델 내부 정보 없이 생성된 글만으로 동작한다. 이 방법은 WikiBio 데이터셋에서 GPT-3가 쓴 인물 소개 문장의 사실성을 사람이 주석한 자료로 평가되었다. 그러나 응답을 여러 번 생성해야 하므로 비용이 늘고, 자유롭게 쓴 글의 사실성을 보는 방법이라, 라벨이 조항 원문의 어느 구간에 근거하는지를 확인하는 용도로는 설계되지 않았다. 본 연구의 FB-Check는 여러 번 표집하는 대신, 라벨을 만든 모델이 낸 근거 구간이 원문에 있는지를 확인하고 그 근거만으로 판단을 반복하여 라벨과 근거 사이의 일관성을 본다.


### 2.3 법률 텍스트와 약관 불공정 조항 탐지

약관은 사업자가 미리 정한 계약 조건이라 소비자에게 불리한 조항이 섞일 수 있으며, 이를 가려내는 데에는 법률 전문가의 시간이 든다. Lippi 등[9]은 이 과정을 부분적으로 자동화하기 위해 CLAUDETTE를 제안하였다. 이 시스템은 온라인 약관에서 소비자에게 불공정할 수 있는 조항을 기계 학습으로 탐지하고 유형별로 분류하며, 전문가가 기계가 가려낸 조항에 집중할 수 있게 한다. 이 연구가 구축한 주석 코퍼스는 영어 약관 문장의 공개 데이터셋 UNFAIR-ToS의 바탕이 되었다. 다만 영어 약관만 다루며, 라벨을 사람이 붙이는 것을 전제로 한다.

법률 텍스트를 위한 언어 모델과 데이터셋도 제안되었다. Chalkidis 등[10]은 BERT를 법률 분야에 적용하는 방법으로 원래 모델을 그대로 쓰는 것, 법률 말뭉치로 추가 사전 학습하는 것, 처음부터 법률 말뭉치로 사전 학습하는 것을 비교하고, 입법과 판례, 계약 등 12GB의 영어 법률 텍스트로 학습한 LEGAL-BERT 모델군을 공개하였다. Hendrycks 등[11]은 법률 전문가가 계약서 500여 건에 41가지 중요 조항 유형을 표시한 13,000여 개의 주석으로 구성된 CUAD를 구축하여 계약 검토 과제의 기준을 마련하였다. 이 연구들은 모두 영어 법률 텍스트를 대상으로 하며, 사람이 단 라벨의 품질을 높이는 데 초점을 둔다.

정리하면, 선행 연구는 자동 라벨링의 비용 절감, 라벨 노이즈 탐지, 자기일관성 검사, 법률 텍스트 분류를 각각 다루었으나, 본 연구가 조사한 범위에서는 한국어 약관의 위반 조항 라벨을 대상으로 LLM이 낸 라벨과 근거 구간의 일관성을 검증하고 그 필터링의 효과와 손실을 함께 분석한 연구를 찾지 못하였다.


## Ⅲ. 본  론

제안하는 FB-Check는 LLM이 생성한 라벨마다 그 근거를 조항 원문에서 확인하고, 근거만 보고 다시 판단하여 라벨을 유지할지 제외할지 결정한다. 그림 1은 FB-Check의 처리 흐름을 보여 준다. 조항 원문이 입력되면 forward 단계에서 LLM이 라벨과 근거 구간을 내고, backward 단계에서 근거 구간을 원문에서 찾으며, verify 단계에서 근거 구간만으로 재판단하여 CLEAN 또는 NOISE를 판정한다. 판정이 CLEAN이면 라벨을 유지하고 NOISE이면 제외한다.

*[그림 위치: PAPER_FINAL.docx 참조]*

*Fig. 1 Process diagram of FB-Check.*


### 3.1 Forward: 라벨과 근거 구간 생성

Forward 단계에서 LLM은 조항 원문 C를 읽고 위반 조항 집합 A, 위험 수준 r, 근거 구간 E를 출력한다. 이 LLM 호출을 함수 f로 쓰면 식 (1)과 같다.

$$
(A,\, r,\, E) = f(C) \tag{1}
$$

근거 구간 E는 원문에서 그대로 복사한 문구여야 한다. 위험 수준 r은 Low, Medium, High 중 하나이며, 위반이 없으면 A와 E는 빈 값이고 r은 Low이다. 위반 여부는 A가 비어 있지 않은지로 정한다. UNFAIR-ToS의 라벨에는 위험 수준이 없으므로 r을 쓰지 않고, A는 불공정 유형의 집합이다. 라벨을 만든 생성 모델은 4.1절에서 설명한다.


### 3.2 Backward: 근거 구간의 원문 확인

Backward 단계에서는 forward가 낸 근거 구간 E가 조항 원문 C에 실제로 존재하는지를 확인하고, 존재하면 1, 아니면 0인 값을 b(E, C)로 나타낸다(식 (2)). 존재 여부는 쪽 번호와 표의 괘선, 공백을 제거한 문자열끼리 비교하며, 완전히 일치하지 않아도 가장 긴 연속 일치 구간이 근거 구간 길이의 85% 이상이면 존재하는 것으로 본다. 근거 구간이 10자 미만이면 존재하지 않는 것으로 본다.

$$
b(E, C) = \begin{cases} 1, & E\text{가 }C\text{에 존재하는 경우} \\ 0, & \text{그 밖의 경우} \end{cases} \tag{2}
$$

위반으로 판단했는데(A ≠ ∅) 근거 구간이 원문에 없으면(b(E, C) = 0), 그 라벨은 근거를 확인할 수 없으므로 NOISE로 판정하며, 이 사유를 근거 미확인이라 부른다. 이 검사는 LLM이 원문에 없는 근거를 지어낸 경우를 걸러내기 위한 것이다. 위반이 없는 라벨은 근거 구간이 없으므로 검사하지 않는다.


### 3.3 Verify: 근거 구간만으로 재판단과 판정

Verify 단계에서 LLM은 원문 전체가 아니라 근거 구간만을 보고 같은 질문에 다시 답한다. 위반이 없어 근거 구간이 없는 경우에는 원문 전체를 본다. 이 두 번째 LLM 호출을 함수 g로 쓰고 재판단한 위반 조항 집합과 위험 수준을 (A′, r′)라 하면 식 (3)과 같다.

$$
(A',\, r') = \begin{cases} g(E), & A \neq \varnothing \\ g(C), & A = \varnothing \end{cases} \tag{3}
$$

재판단이 끝나면 라벨을 남길지 정한다. 라벨은 다음 세 질문에 모두 "그렇다"로 답할 수 있을 때만 CLEAN이 된다. 첫째, 근거 구간이 원문에 있는가. 둘째, 재판단한 위험 수준이 처음과 같은가. 셋째, 처음의 위반 조항과 재판단한 위반 조항이 겹치는가. 각 질문의 답이 그렇다면 1, 아니라면 0으로 두고 이를 $c_1$, $c_2$, $c_3$라 하면 판정은 식 (4)와 같다.

$$
\mathrm{CLEAN}(C) = c_1 \cdot c_2 \cdot c_3 \tag{4}
$$

$$
c_1 = \mathbb{1}\big[A = \varnothing \vee b(E, C) = 1\big]
$$

$$
c_2 = \mathbb{1}\big[r' = r\big]
$$

$$
c_3 = \mathbb{1}\big[r = \mathrm{Low} \vee A \cap A' \neq \varnothing\big]
$$

$c_1$은 위반이 없거나 근거 구간이 원문에 있으면 1이다. $c_2$는 재판단한 위험 수준이 처음과 같으면 1이다. $c_3$은 위험 수준이 Low이거나 두 조항 집합이 하나 이상 겹치면 1이며, 위험 수준이 Low일 때는 조항을 비교하지 않는다.

세 값 중 하나라도 0이면 그 라벨은 NOISE로 판정한다. 질문은 $c_1$, $c_2$, $c_3$ 순서로 확인하고, 처음으로 0이 된 질문이 NOISE의 사유가 된다. $c_1$이 0이면 근거 미확인, $c_2$가 0이면 라벨 불일치, $c_3$이 0이면 조항 불일치이다. UNFAIR-ToS의 라벨에는 위험 수준이 없으므로 $c_2$에서는 위반 여부가 같은지를 비교하고, $c_3$에서는 위반인 경우에 불공정 유형이 하나 이상 겹치는지를 본다.


### 3.4 평가 지표

라벨의 품질은 레코드 단위 F1로 측정한다. 레코드 i에서 LLM이 낸 라벨 집합을 $F_i$, 정답 집합을 $G_i$라 하면 F1은 식 (5)와 같다.

$$
F1_i = \frac{2\,|F_i \cap G_i|}{|F_i| + |G_i|} \tag{5}
$$

필터의 이득(gain)은 FB-Check가 남긴 레코드 집합 K의 평균 F1에서, 기준 규칙이 같은 수만큼 남긴 레코드 집합 R의 평균 F1의 기댓값을 뺀 값으로 식 (6)과 같이 정의한다.

$$
\mathrm{gain} = \frac{1}{|K|}\sum_{i \in K} F1_i - \mathbb{E}\!\left[\frac{1}{|R|}\sum_{i \in R} F1_i\right] \tag{6}
$$

식 (6)의 평균은 라벨이 비어 있지 않은 레코드에 대해서만 계산한다. R은 무작위 유지, 모델 다수결 등 비교 기준에 따라 달라지며, 기댓값은 10,000회 반복 표본으로 추정한다. 불확실성은 부트스트랩 95% 신뢰구간과 최소 검출 효과(MDE80)로 나타내고, 신뢰구간이 0을 포함하면 미판정으로 기록한다.


## Ⅳ. 실험 및 결과


### 4.1 실험 설정

실험에는 세 종류의 데이터를 사용하였다(표 1). AI Hub는 한국어 약관 데이터로, 조항 단위 전문가 주석을 정답으로 사용한다. 평가에는 길이가 1,500자 이하인 조항 중 위반 조항 2,575건 전부와 같은 수의 공정 조항을 무작위로 뽑아 합친 5,150건을 사용하였다. 여기서 평가 대상인 LLM 생성 라벨은 Qwen2.5-14B-Instruct[12]가 붙인 라벨이고, AI Hub의 전문가 주석은 이를 채점하는 정답이다. 이 모델은 한국어를 포함한 다국어를 지원하며, 4비트로 양자화[13]하여 Transformers[14]로 로컬에서 그리디 디코딩으로 실행하였다. AI Hub 데이터는 공정거래위원회 의결서를 가공한 것이어서, 공백과 기호를 제거한 30자 조각이 평가용 의결서와 겹치는 조항 376건은 평가에서 제외하였다.

UNFAIR-ToS[15]는 영어 약관 문장의 공개 사람 라벨로, AI Hub와 출처가 다른 독립된 점검용으로 추가하였으며, 라벨은 같은 모델이 붙였다. 길이 조건(10~1,500자)을 만족하는 위반 1,029문장 전부와 같은 수(1,029문장)의 무작위 공정 문장을 사용하였으며, 영어라는 언어 차이가 결과 차이의 원인일 수 있다. 공정거래위원회(KFTC) 의결서 255건은 의결서에서 인용한 조항을 대리 정답으로 삼은 소규모 평가 데이터셋이며, 이 라벨은 GPT-4o가 붙였다. 하류 학습 실험(4.5절)의 학습 데이터는 4.5절에서 따로 설명한다.

*Table. 1 Datasets and ground truth.*
| Dataset | Language | Evaluation set | Ground truth | LLM label |
|---|---|---|---|---|
| AI Hub terms | Korean | 5,150 clauses (2,575 violation + 2,575 fair) | Expert article labels | Qwen2.5-14B |
| UNFAIR-ToS | English | 2,058 sentences (1,029 unfair + 1,029 fair) | Public human labels (8 types) | Qwen2.5-14B |
| KFTC decisions | Korean | 255 decisions | Articles cited in the decisions (proxy) | GPT-4o |

FB-Check의 효과는 다음과 같이 세 가지 기준과 비교하여 평가하였다(표 2). K1은 무작위 선택이다. 전체 라벨에서 FB-Check가 남긴 수와 같은 수를 무작위로 뽑는 과정을 반복하여 평균 F1을 구하며, FB-Check의 선택이 우연보다 나은지를 가리는 가장 기본적인 기준이다. UNFAIR-ToS에서는 불공정 유형의 비율을 맞추어 뽑는 층화 무작위도 함께 사용하였다.

K2는 모델 다수결이다. Qwen2.5-14B가 붙인 라벨을, 서로 다른 소형 LLM 6개(Gemma3 2종, Qwen 4종; 이하 투표자 모델)에게 같은 방식으로 다시 판단하게 한다. 투표자 모델의 답이 처음 라벨과 완전히 같으면 동의한 것으로 세고, 답을 해석할 수 없으면(파싱 실패) 동의하지 않은 것으로 센다. 다수결은 두 규칙으로 구현하였다. M1은 6개 중 4개 이상이 동의한 라벨만 남기는 일반적인 다수결이며, 남기는 수가 정해지지 않는다. M2는 동의한 투표자 수가 많은 라벨부터 FB-Check가 남긴 수만큼 남기며, 같은 수로 비교하기 위한 주된 기준이다. 동점은 고정된 무작위 순서로 정한다.

K3은 누락 검사이다. 누락은 필터가 거르지 못하는 비어 있는 라벨로, FB-Check는 LLM이 낸 라벨의 일관성만 보기 때문에 위반을 놓친 경우는 잡아내지 못한다. K3은 FB-Check가 CLEAN으로 판정한 조항으로 학습한 KoELECTRA 기반 조항 분류기가 위반으로 보는 빈 라벨을 누락으로 표시하고, 표시한 뒤에 데이터 오류율이 얼마나 줄었는지를 본다.


하류 분류기와 누락 검사에는 ELECTRA[16] 방식으로 사전 학습한 한국어 모델 KoELECTRA-base[17]를 기반으로 한 조항 분류기를 사용하였다.

*Table. 2 Comparison baselines.*
| ID | Baseline | What it keeps |
|---|---|---|
| K1 | Random, same count | Random subset of the size FB-Check keeps |
| K2 | Majority vote | Labels most agreed with by six LLM voters (same count) |
| K3 | Recall check | FB-Check plus recovery of missed violations |

재현성을 위해 판정 기준은 실험 전에 문서로 기록하였으며, 문서 작성 시점을 해시로 증명할 수 있는 것은 K2와 5,150건 하류 평가뿐이다. 증거 수준 A(독립 재현)에 해당하는 결과는 없다. 코드, 사전 등록 문서와 SHA-256 해시, 집계 결과는 저장소 [URL]에 공개한다. 디코딩이 결정적이므로 같은 환경에서 같은 결과가 나오며, UNFAIR-ToS 실험은 판정 기준을 실행 전에 문서로 고정하고 해시를 기록한 뒤 재실행하였을 때 2,058문장 모두에서 같은 판정과 같은 이득 값이 재현되었다. AI Hub 원자료·라벨·색인은 이용 조건상 공개하지 않으며, 이용 승인을 받아 직접 내려받아야 한다. GPT가 만든 라벨 데이터는 재호출 시 근사 재현만 가능하다.


### 4.2 FB-Check의 판정 분포

AI Hub 5,150건 중 출력 파싱에 실패한 21건은 CLEAN과 NOISE 어느 쪽으로도 판정하지 않고 제외하였으며(5,129건), UNFAIR-ToS도 같은 이유로 18건을 제외한 2,040문장을 대상으로 하였다. 이 제외는 사전 등록 이후에 정한 사후 변경이어서, AI Hub의 K2와 필터 규칙 값은 5,129건으로 다시 계산하였다. 표 3은 FB-Check의 판정 결과와 NOISE의 사유를 데이터셋별로 정리한 것이다(사유별 비율은 NOISE 중 비율). CLEAN으로 남은 라벨은 AI Hub 3,520건(68.6%), UNFAIR-ToS 1,806건(88.5%)이다. NOISE의 사유는 AI Hub에서 라벨 불일치가 71%(1,142건)로 가장 많았고, 조항 불일치가 15%(237건), 근거 미확인이 14%(230건)였다. UNFAIR-ToS에서는 라벨 불일치가 47%(111건), 근거 미확인이 38%(89건), 조항 불일치가 15%(34건)였다. 두 데이터는 규칙과 라벨 공간이 달라 직접 비교용이 아니라 기술 통계로만 본다.

*Table. 3 Verdicts of FB-Check (NOISE reasons as share of NOISE; rules differ, descriptive only).*

| Verdict | AI Hub | UNFAIR-ToS |
|---|---|---|
| Evaluated | 5,129 | 2,040 |
| CLEAN | 3,520 (68.6%) | 1,806 (88.5%) |
| NOISE | 1,609 (31.4%) | 234 (11.5%) |
| Label mismatch | 1,142 (71%) | 111 (47%) |
| Article mismatch | 237 (15%) | 34 (15%) |
| Evidence not found | 230 (14%) | 89 (38%) |

### 4.3 기준선과의 비교(K1~K3)

표 4와 그림 2에 결과를 요약한다. 같은 수를 무작위로 남긴 것과 비교하면(K1), AI Hub에서 FB-Check가 남긴 라벨의 평균 F1은 39.2%로 무작위의 32.2%보다 7.0%p 높았다(순열 p<0.0001, MDE80 1.6%p). UNFAIR-ToS에서는 유형 층화 무작위 대비 2.17%p(95% CI [1.20, 3.23])였고, 단순 무작위 대비로는 2.24%p였다. 반면 KFTC 의결서 255건에서는 −0.6%p(95% CI [−5.7, 4.3])로 무작위와 구분되지 않았다. AI Hub에서 위험 등급으로 층화하면 이득은 2.9%p(사후 분석)로 줄었고, "High 등급만 남김"이라는 단순 규칙(F1 43.9)이 FB-Check(39.2)보다 높았다.

*Table. 4 Filtering effect against baselines (percentage points; –: not run).*
| Test | AI Hub | UNFAIR-ToS | KFTC decisions |
|---|---|---|---|
| K1 gain vs. random | +7.0 (perm. p<0.0001) | +2.17 [1.20, 3.23] (type-stratified) | -0.6 [-5.7, 4.3] |
| K2 gain vs. majority (M2) | +5.14 [2.75, 7.56] | +0.22 [-0.93, +1.41] (equivalent within +/-1.5) | – |
| K3 error-rate change | -7.49 [-8.93, -6.02] (28.8% to 21.3%) | – | – |

*[그림 위치: PAPER_FINAL.docx 참조]*

*Fig. 2 Gain of FB-Check against random and majority baselines.*

모델 다수결(K2)과 비교하면, 투표자 모델 6개 중 처음 라벨과 같은 답을 낸 수가 많은 순서로 FB-Check와 같은 수를 남기는 M2에 대해, AI Hub에서는 FB-Check의 평균 F1이 5.14%p 높았다(95% CI [2.75, 7.56]). UNFAIR-ToS에서는 +0.22%p(95% CI [−0.93, +1.41], MDE80 1.24%p)로, 사전에 정한 동등 범위 ±1.5%p 안에 들었다. 여기서 "동등"은 같다는 뜻이 아니라 구분되지 않는다는 뜻이며, 이 범위는 FB-Check 자신의 이득(2.24%p)의 약 2/3에 해당할 만큼 넓다. 투표자 모델 6개 중 4개가 Qwen 계열이어서 독립된 표가 아니라는 점도 함께 고려해야 한다. M1은 AI Hub에서 이득이 크지만(+19.6%p) 971건만 남기고 올바른 라벨의 75%를 버린다(표 5). M1은 남기는 수가 FB-Check와 달라 직접 비교할 수 없으므로, 같은 수로 맞춘 M2를 주된 기준으로 삼는다.

*Table. 5 Filter rules by dataset: gain over random keep and harm to correct labels (percentage points; M1 is not count-matched).*

| Rule | AI Hub: kept | AI Hub: gain | AI Hub: harm (%) | UNFAIR-ToS: kept | UNFAIR-ToS: gain | UNFAIR-ToS: harm (%) |
|---|---|---|---|---|---|---|
| FB-Check | 3,520 | +7.04 | 15.6 | 1,806 | +2.24 | 7.1 |
| M1 (4 or more of 6 agree) | 971 | +19.61 | 75.1 | 1,391 | +5.88 | 25.0 |
| M2 (same count) | 3,520 | +1.89 | 27.4 | 1,806 | +2.03 | 6.3 |

누락 검사(K3)는 필터가 거르지 못한 비어 있는 라벨(누락)을 훈련된 KoELECTRA 기반 조항 분류기(인코더)로 표시하는 검사이다. 이 분류기는 FB-Check가 CLEAN으로 판정한 조항에 AI Hub 학습 절반의 공정 조항 1,500건을 더해 학습하고, 임계값은 AI Hub 학습 절반으로 재조정한 것이다. AI Hub 평가 절반(2,571행)에서 데이터 오류율이 28.8%에서 21.3%로 줄었다(차이 −7.49%p, 95% CI [−8.93, −6.02]). 이 결과는 AI Hub 한 데이터에 한정되며, GPT 라벨 학습 데이터에서는 검사가 작동하지 않았다.



### 4.4 필터링으로 제외된 올바른 라벨

필터는 올바른 라벨도 제외한다. AI Hub 위반 행에서 정답과 일치한 라벨 574개 중 324개(56.4%)가 NOISE로 제외되었다(표 6). 공정 행까지 포함한 전체 올바른 라벨의 손상률은 15.6%이나, 모집단이 다르므로 두 수치를 섞어 쓰지 않는다. 제외한 라벨을 빈 예측으로 셀 때 UNFAIR-ToS 위반 행의 라벨 F1은 81.45에서 73.01로, KFTC 의결서 255건에서는 54.6에서 43.1로 낮아졌다. 이 값은 학습된 분류기의 성능이 아니라 라벨과 정답의 일치를 나타낸다. 손실은 조항마다 크게 달랐다(그림 3).

*Table. 6 Cost of filtering.*
| Measure | Population | Value |
|---|---|---|
| Correct violation labels removed | AI Hub violation rows | 56.4% (324/574) |
| Correct labels harmed (all rows) | AI Hub, 5,129 rows (21 parse failures excluded) | 15.6% |
| Label F1, filtered as empty | UNFAIR-ToS violation rows | 81.45 to 73.01 |
| Label F1, filtered as empty | KFTC decisions | 54.6 to 43.1 |

*[그림 위치: PAPER_FINAL.docx 참조]*

*Fig. 3 Correct labels removed by FB-Check, by article (AI Hub violation rows; multi-article rows counted in each article).*

효과의 크기는 데이터셋에 따라 달랐다. FB-Check의 이득은 AI Hub(+7.04%p)에서 UNFAIR-ToS(+2.24%p)보다 컸고, 다수결의 이득은 비슷했다(1.89, 2.03). 처음 라벨이 이미 정확한 데이터에서는 개선할 여지가 작을 수 있다. 유지 비율, 언어, 정답 출처, 라벨 공간, 규칙의 차이도 후보이지만, 어느 것이 원인인지 검증하는 실험은 하지 않았으므로 가설로 남긴다.

### 4.5 하류 학습

FB-Check로 남긴 데이터로 분류기를 학습하면 어떻게 되는지 확인하기 위해, 한국어 사전학습 모델 KoELECTRA-base[17]를 조항 분류용으로 미세 조정하여 비교하였다. 학습 데이터는 KFTC 의결서 조항과 표준계약서 조항 4,465건에 GPT-4o가 붙인 라벨이다. 이 중 FB-Check가 CLEAN으로 판정한 3,352건(표준계약서 1,808건, KFTC 1,544건)과, 같은 수인 3,352건을 무작위로 남긴 데이터로 각각 20개 시드를 학습하였다. 이 실험의 FB-Check는 forward와 verify를 모두 GPT-4o로 수행한 것이어서 4.1절의 Qwen2.5-14B 기반 평가와 다르다. 문서 단위 분리와 최소 지지도 조건을 적용한 뒤 실제 학습에 쓰인 조항 수는 시드에 따라 FB-Check 유지 1,741~2,053건, 무작위 유지 1,820~2,051건이었다.

성능은 표 1의 FB-Check 평가와 같은 AI Hub 평가 조항 5,150건(위반 2,575건, 공정 2,575건)에서 비교하였다(표 7, 그림 4). 학습 설정은 에폭 10, 배치 크기 16, 학습률 3e-5, 최대 입력 길이 512 토큰이며 두 경우에 같다.

AUROC 차이는 +1.62%p(95% CI [−0.33, +3.58])로 미판정이었고, 재현율 80%에서의 오경보 차이도 미판정이었다. 조항 단위 F1은 −2.64%p(95% CI [−4.23, −1.06])로 무작위 유지가 더 높았다. 공정 조항 전체를 쓴 이전 평가 구성(8,672건)에서도 AUROC +1.50%p(95% CI [−0.41, +3.41]), 조항 단위 F1 −2.65%p(95% CI [−4.22, −1.08])로 판정이 같았다. 지표에 따라 결과가 다르며, 이는 하류 활용이 불가능하다는 뜻이 아니라 개선이 확인되지 않았다는 뜻이다.

*Table. 7 Downstream classifier (KoELECTRA-base): FB-Check keep minus random keep (AI Hub evaluation, 5,150 clauses, 20 seeds).*
| Metric | Difference (pp) | 95% CI | Verdict |
|---|---|---|---|
| AUROC | +1.62 | [-0.33, +3.58] | Inconclusive |
| False alarm at recall 80 | -2.44 | [-5.81, +0.94] | Inconclusive |
| Article-level F1 | -2.64 | [-4.23, -1.06] | Random keep better |

*[그림 위치: PAPER_FINAL.docx 참조]*

*Fig. 4 Downstream differences between FB-Check keep and random keep.*


### 4.6 한계

본 연구의 결과는 다음과 같은 한계를 가진다. 첫째, 증거의 독립성이 충분하지 않다. 독립 재현에 해당하는 결과가 없으며, AI Hub와 KFTC 자료는 서로 독립이 아니고 UNFAIR-ToS에는 문서 군집 정보가 없다. 사전 등록 문서의 작성 시점을 해시로 증명할 수 있는 결과는 일부에 그치며, UNFAIR-ToS의 첫 실행 기록은 해시가 재현되지 않는다. 평가셋은 이미 결과를 확인한 데이터이며, 정답도 전문가 주석, 공개 사람 라벨, 의결서 인용(대리 정답)으로 성격이 서로 다르다.

둘째, 효과의 범위가 제한적이다. KFTC 의결서 255건에서는 무작위와 구분되지 않았고 "High만 남김" 규칙이 더 높았다. 다수결에 대한 우위는 AI Hub에서만 나타났고, 누락 검사 역시 AI Hub 한 데이터에서만 효과가 있었다. 하류 학습에서는 AUROC가 미판정이었고 조항 단위 F1은 무작위 유지보다 낮았다. 데이터셋 간 효과 차이의 원인은 검증하지 않았다.

셋째, 실험은 약관 위반 라벨에 한정되어 있어 다른 법률 라벨로 일반화할 수 없다. 또한 AI Hub 이용 조건에 따라 원자료와 라벨은 공개하지 않고 통계만 보고한다.


## Ⅴ. 결  론

본 연구는 LLM이 생성한 약관 위반 라벨의 신뢰성을 검증하는 방법(FB-Check)을 제안하고, 검증 기반 필터링의 효과와 한계를 한국어 약관, 영어 약관, 공정거래위원회 의결서 데이터에서 함께 분석하였다. FB-Check는 LLM이 낸 라벨과 근거 구간을 원문에서 다시 확인하고, 근거만으로 판단을 반복하여 일관성이 깨진 라벨을 제외한다.

실험 결과, 남긴 라벨은 같은 수를 무작위로 남긴 것보다 정답과 일치하는 정도가 높았다(AI Hub +7.0%p, UNFAIR-ToS +2.2%p). AI Hub에서는 모델 다수결 필터보다도 높았으나(+5.1%p), UNFAIR-ToS에서는 다수결과 구분되지 않았다. 반면 조항 귀속이 비교적 명확한 KFTC 의결서 255건에서는 무작위와 구분되지 않았고, 올바른 라벨도 많이 제거되었다. 하류 학습 성능은 AUROC에서 미판정이었고, 조항 단위 F1은 무작위 유지보다 낮았다.

결론적으로 검증 기반 필터링은 데이터에 따라 효과가 달라지는 선택 도구이며, 적용 전에 손실과 데이터 특성을 함께 확인해야 한다. 향후에는 독립된 한국어 데이터에서의 재현과 데이터셋 간 효과 차이의 원인을 검증하는 연구를 수행할 계획이다.








## ACKNOWLEDGEMENTS

This research used data from AI Hub (aihub.or.kr), which is the result of a project of the National Information Society Agency (NIA), Korea.


## REFERENCES

[1] F. Gilardi, M. Alizadeh, and M. Kubli, "ChatGPT outperforms crowd workers for text-annotation tasks," Proceedings of the National Academy of Sciences, vol. 120, no. 30, Jul. 2023. DOI: 10.1073/pnas.2305016120.

[2] B. Frenay and M. Verleysen, "Classification in the presence of label noise: A survey," IEEE Transactions on Neural Networks and Learning Systems, vol. 25, no. 5, pp. 845-869, May 2014. DOI: 10.1109/TNNLS.2013.2292894.

[3] S. Wang, Y. Liu, Y. Xu, C. Zhu, et al., "Want to reduce labeling cost? GPT-3 can help," in Findings of the Association for Computational Linguistics: EMNLP 2021, pp. 4195-4205, 2021. DOI: 10.18653/v1/2021.findings-emnlp.354.

[4] A. Ratner, S. H. Bach, H. Ehrenberg, J. Fries, et al., "Snorkel: Rapid training data creation with weak supervision," Proceedings of the VLDB Endowment, vol. 11, no. 3, pp. 269-282, Nov. 2017. DOI: 10.14778/3157794.3157797.

[5] C. Zhang, S. Bengio, M. Hardt, B. Recht, et al., "Understanding deep learning requires rethinking generalization," arXiv preprint arXiv:1611.03530, Nov. 2016. DOI: 10.48550/arXiv.1611.03530.

[6] C. G. Northcutt, L. Jiang, and I. L. Chuang, "Confident learning: Estimating uncertainty in dataset labels," Journal of Artificial Intelligence Research, vol. 70, pp. 1373-1411, Apr. 2021. DOI: 10.1613/jair.1.12125.

[7] X. Wang, J. Wei, D. Schuurmans, Q. Le, et al., "Self-consistency improves chain of thought reasoning in language models," arXiv preprint arXiv:2203.11171, Mar. 2022. DOI: 10.48550/arXiv.2203.11171.

[8] P. Manakul, A. Liusie, and M. J. F. Gales, "SelfCheckGPT: Zero-resource black-box hallucination detection for generative large language models," in Proceedings of the 2023 Conference on Empirical Methods in Natural Language Processing, pp. 9004-9017, 2023. DOI: 10.18653/v1/2023.emnlp-main.557.

[9] M. Lippi, P. Palka, G. Contissa, F. Lagioia, et al., "CLAUDETTE: An automated detector of potentially unfair clauses in online terms of service," Artificial Intelligence and Law, vol. 27, no. 2, pp. 117-139, Feb. 2019. DOI: 10.1007/s10506-019-09243-2.

[10] I. Chalkidis, M. Fergadiotis, P. Malakasiotis, N. Aletras, et al., "LEGAL-BERT: The muppets straight out of law school," in Findings of the Association for Computational Linguistics: EMNLP 2020, pp. 2898-2904, 2020. DOI: 10.18653/v1/2020.findings-emnlp.261.

[11] D. Hendrycks, C. Burns, A. Chen, S. Ball, et al., "CUAD: An expert-annotated NLP dataset for legal contract review," arXiv preprint arXiv:2103.06268, Mar. 2021. DOI: 10.48550/arXiv.2103.06268.

[12] A. Yang, B. Yang, et al., "Qwen2.5 technical report," arXiv preprint arXiv:2412.15115, Dec. 2024. DOI: 10.48550/arXiv.2412.15115.

[13] T. Dettmers, A. Pagnoni, A. Holtzman, and L. Zettlemoyer, "QLoRA: Efficient finetuning of quantized LLMs," arXiv preprint arXiv:2305.14314, May 2023. DOI: 10.48550/arXiv.2305.14314.

[14] T. Wolf, et al., "Transformers: State-of-the-art natural language processing," in Proceedings of the 2020 Conference on Empirical Methods in Natural Language Processing: System Demonstrations, pp. 38-45, 2020. DOI: 10.18653/v1/2020.emnlp-demos.6.

[15] I. Chalkidis, A. Jana, D. Hartung, M. Bommarito, et al., "LexGLUE: A benchmark dataset for legal language understanding in English," in Proceedings of the 60th Annual Meeting of the Association for Computational Linguistics (Volume 1: Long Papers), pp. 4310-4330, 2022. DOI: 10.18653/v1/2022.acl-long.297.

[16] K. Clark, M.-T. Luong, Q. V. Le, and C. D. Manning, "ELECTRA: Pre-training text encoders as discriminators rather than generators," in Proceedings of the 8th International Conference on Learning Representations, 2020. DOI: 10.48550/arXiv.2003.10555.

[17] J. Park. KoELECTRA: Pretrained ELECTRA Model for Korean [Internet]. Available: https://github.com/monologg/KoELECTRA.
