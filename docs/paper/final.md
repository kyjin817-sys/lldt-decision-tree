# 제한적 Look-ahead를 이용한 단일 의사결정나무의 분할 선택

**Split Selection for Single Decision Trees with Limited Look-ahead**

정고운, 김유진, 한지빈 (가천대학교 스마트팩토리전공)

Goun Jeong, Yujin Kim, Jivin Han (Smart Factory Major, Gachon University, Republic of Korea)

---

## 초록 (ABSTRACT)

본 연구는 단일 의사결정나무에서 Look-ahead의 계산 비용을 줄이면서 분할 선택을 개선하는 방법을 다룬다. CART는 각 노드에서 현재 불순도 감소가 가장 큰 분할을 고르지만, 현재 노드에서의 최적 분할이 전체 트리에서도 최적이라는 보장은 없다. 모든 분할 조합을 탐색하기에는 계산 비용이 너무 크므로, 본 연구는 한 단계 아래의 분할 결과까지 고려하는 Look-ahead를 제한된 범위에서 적용한 의사결정나무(LLDT)를 구성한다. LLDT는 각 노드에서 이득 상위 3개 후보를 고른 뒤, 각 후보로 나눈 두 자식 노드에서 얻을 수 있는 최고 이득을 더한 2단계 점수로 분할을 고르며, 자식에서는 상위 약 $\sqrt{d}$개 변수만 평가하여 추가 비용을 줄인다. 모델 비교와 선정에 쓴 OpenML 데이터셋 26종에서 LLDT의 Macro-F1은 CART보다 0.87%p 높았다(19승 7패, 비교한 16개 모델 전체로 보정한 p = 0.015). LLDT는 77%의 run에서 루트나 깊이 1의 분할을 CART와 다르게 골랐고, 루트를 바꾼 run의 74%가 CART보다 높아, CART가 현재 노드에서 고른 최적 분할이 전체 트리에서는 최선이 아닌 경우가 적지 않았다. 트리 깊이와 seed 간 편차는 CART와 비슷하였고, 잎 수는 1.15배, 학습 시간은 데이터셋별 중앙값 1.75배였다. 후보를 제한하지 않은 기존 한 단계 Look-ahead와는 유의한 성능 차이가 없었고(p = 0.94), 학습 시간은 데이터셋별 중앙값 9.4배 짧았다. 최신 방법인 LicketySPLIT은 평균 Macro-F1이 0.37%p 높고 트리가 더 작았으나 성능 차이는 유의하지 않았고(p = 0.303), 학습 시간은 LLDT가 더 짧았다. 한편 실행 전에 가설을 고정한 새 데이터 16종(모두 이진·균형)에서는 CART 대비 개선이 재현되지 않았다(+0.01%p, 단측 p = 0.550). 따라서 LLDT는 성능과 계산 비용 사이의 절충안이며, 이득이 커지는 데이터 조건은 추가 검증이 필요하다.

**INDEX TERMS** 의사결정나무, Look-ahead, 분할 선택, 확률적 분할, 해석 가능한 모델

---

## I. 서론 (INTRODUCTION)

정형 데이터에서는 여전히 트리 기반 모델이 딥러닝과 대등하거나 더 나은 성능을 보인다 [1], [2]. 그 가운데 단일 의사결정나무는 예측 근거를 분할 규칙의 경로로 보여 주고 추론 비용이 작아, 판정 근거를 사람이 확인해야 하는 제조 품질관리 같은 분야에 적합하다 [3], [4]. CART [4]는 각 노드에서 불순도를 가장 많이 줄이는 분할, 즉 현재 노드에서 최적인 분할을 고르는 탐욕적 알고리즘이다. 그러나 현재 노드에서의 최적 분할이 전체 트리에서도 최적이라는 보장은 없다. 지금은 이득이 작은 분할이 아래 노드에서 더 좋은 분할을 가능하게 할 수 있기 때문이다. 그렇다고 모든 분할 조합을 탐색하여 최적 트리를 찾는 문제는 NP-Hard [5]이고, 데이터와 변수가 많아지면 계산 비용이 너무 크다.

탐욕적 선택에서 벗어나려는 시도는 여럿 있었다. Choi et al. [6]의 Sparse Probabilistic Split(SPS)은 각 노드에서 확률 $p$로 무작위 분할을 섞으며, 그 앙상블은 제조 데이터에서 경쟁력 있는 성능을 보였다. 그러나 같은 연구에서 단일 트리(SPT)는 세 데이터셋 중 한 곳에서만 CART보다 나았고, 일관된 개선은 앙상블에서 나타났다 [6]. 무작위 분할은 어떤 분할이 이로운지 판단하지 않는다. 분할의 결과를 아래 단계까지 미리 내다보고 고르는 Look-ahead도 기존에 있는 방법이다 [7], [8]. 다만 모든 후보 분할마다 자식의 분할을 평가하면 비용이 후보 수만큼 커지고, 더 멀리 볼수록 경우의 수가 급격히 늘어 최적 트리 탐색 [9]∼[11]과 같은 비용 문제에 이른다.

본 연구의 목표는 이 비용을 줄이면서 단일 트리의 분할 선택을 개선하는 것이다. 본 실험에서 모든 후보를 평가한 한 단계 Look-ahead의 학습 시간은 CART의 중앙값 15.3배였다. 이를 위해 현재 노드의 이득뿐 아니라 한 단계 아래 자식 노드의 분할 결과까지 고려하되, 기존 Look-ahead의 평가 범위를 이득 상위 3개 후보와 자식의 상위 약 $\sqrt{d}$개 변수로 제한한 제한적 Look-ahead 의사결정나무(LLDT)를 적용하고, 제한이 예측 성능과 계산 비용에 미치는 영향을 구성 요소별로 검증한다. 연구질문은 다음과 같다.

- **RQ1**: CART가 현재 노드에서 고른 최적의 분할은 전체 트리에서도 최적인가?
- **RQ2**: 현재 노드의 분할 이득이 작더라도 자식 노드의 분할 이득까지 고려하면 전체 트리의 예측 성능을 개선할 수 있는가?
- **RQ3**: 그 대가로 트리 크기, 깊이, 학습 비용, 학습 안정성은 어떻게 달라지는가?

본 연구의 기여는 다음과 같다. 첫째, 트리를 CART와 노드 단위로 비교하여 현재 노드의 최적 분할이 전체 트리에서는 최선이 아닌 경우가 적지 않고 그 영향이 트리 위쪽에서 크다는 것을 보였다. 둘째, 후보와 평가 변수를 제한해 학습 시간 중앙값 CART의 1.75배로 자식 노드의 결과를 반영하는 LLDT를 구성하고, 후보를 제한하지 않은 기존 한 단계 Look-ahead와 유의한 성능 차이 없이 학습 시간이 데이터셋별 중앙값 9.4배 짧음을 보였다. 셋째, 설계에 쓰지 않은 26종에서 17개 모델을 같은 조건으로 비교하고, 절제 연구로 무작위 탐색보다 후보를 자식의 결과로 고르는 것이 유용함을 보였다. 넷째, 두 제한을 하나씩 켜고 꺼 각각이 성능과 비용에 미치는 영향을 나누어 보이고, 최신 방법인 LicketySPLIT과의 비교와 실행 전에 가설을 고정한 새 데이터 16종으로 LLDT의 위치와 일반화 범위를 확인하였다.

---

## II. 배경 (BACKGROUND)

**현재 노드의 최적 분할과 트리 전체.** 트리의 위쪽 분할은 아래의 모든 노드가 받는 데이터를 정하므로, 위쪽에서 CART와 다른 분할을 고르면 트리 전체가 달라진다. CART와 다른 위쪽 분할이 실제로 더 나은 트리를 만드는 경우가 있는지 보려고, CART와 다른 분할을 무작위로 섞는 확률적 분할 모델 4종의 트리 600개를 같은 fold의 CART 트리와 노드 단위로 비교하였다. 무작위 분할은 분할 노드의 15∼21%에서 일어났지만, 노드가 많은 깊이 4 이상에 약 65%가 몰려 있었고 루트는 2%뿐이었다(Figure 1). 그 결과 시험 예측은 92∼93%가 CART와 같았다.

![무작위 분할의 깊이 분포](../figures/random_split_depth.png)

**Figure 1.** 확률적 분할 모델 4종(SPT, Adaptive SPT, Selective SPT, ASPT)의 깊이별 무작위 분할 분포.

가장 얕은 무작위 분할이 루트였던 run은 CART보다 평균 1.19%p, 깊이 1이었던 run은 0.79%p 낮았다. 그러나 이런 run 233개 중 40%는 CART보다 높았다(이 run들의 평균 +2.08%p). 즉 CART가 현재 노드에서 고른 최적 분할보다 트리 전체로는 더 나은 위쪽 분할이 있는 경우가 적지 않지만, 무작위 선택은 이를 가려내지 못한다. 위쪽 분할을 고를 때 한 단계 아래의 결과까지 평가하는 방법이 필요한 이유이다.

**관련 연구.** Random Forest [12]와 Extra Trees [13]는 무작위성을 앙상블의 다양성에 쓰며, SPS [6]도 일관된 개선은 앙상블에서 나타났다. Look-ahead는 후속 분할까지 보고 분할을 고르지만, 한 단계 더 보는 것이 항상 나은 트리를 만들지는 않으며 [7], 후보 수와 탐색 깊이가 늘수록 비용이 커진다. 계산 예산에 따라 탐색 범위를 조절하는 방법 [8]과 위쪽 몇 단계만 집중 탐색하는 SPLIT [14]이 있고, 혼합정수계획 [9]과 분기한정·동적계획법 [10], [11]은 최적 트리를 찾지만 비용이 크다. Born-Again Tree Ensembles [15]는 앙상블과 같은 출력을 내는 단일 트리가 있음을 보여, 탐욕적 학습이 좋은 단일 트리를 놓친다는 문제의식을 공유한다. 분할 점수 쪽에서는 작은 자식의 지니 이득이 과대추정되는 편향을 보정하는 방법 [16]∼[18]과, 이득을 표본 수로 정규화하는 부스팅의 방식 [19], [20]이 있다. 이들이 남긴 문제와 LLDT의 대응을 Table 1에 정리하였다.

**Table 1. 선행연구의 남은 문제와 LLDT의 대응**

| 선행연구 | 남은 문제 | LLDT의 대응 | 확인 |
|---|---|---|---|
| CART [4] | 현재 최적 분할이 트리 전체의 최적임을 보장하지 않음 | 자식의 이득까지 더한 2단계 점수 | V, VII-A |
| SPS [6] | 단일 트리의 개선은 데이터에 따라 다름 | 무작위 대신 자식의 이득으로 후보 선택 | VI |
| 한 단계 Look-ahead [7] | 모든 후보를 평가해 비용이 큼 | 부모 후보 3개, 자식 변수 약 √d개로 제한 | VIII-A |
| 예산형 탐색 [8] | 예산을 정해야 하고 클수록 비용 증가 | 탐색량을 작은 값으로 고정 | VIII-A |
| 최적 트리 [9]∼[11] | 데이터와 깊이가 커지면 비용 급증 | 전역 최적 대신 국소 2단계 탐색 | — |
| SPLIT, LicketySPLIT [14] | 입력을 이진 변수로 바꾸는 과정이 필요 | 연속 변수를 그대로 사용 | VIII-B |

---

## III. 방법 (METHODOLOGY)

### A. 기호와 CART의 분할 선택

노드 데이터 $S$(표본 $n$개)에서 변수 $j$의 인접 값 중점 가운데 양쪽 자식이 최소 잎 크기 이상인 것을 분할 후보로 두고, 분할 $(j, s)$의 지니 이득을 식 (1)로 계산한다.

$$\Delta(j, s) = \mathrm{Gini}(S) - \frac{n_L}{n}\mathrm{Gini}(S_L) - \frac{n_R}{n}\mathrm{Gini}(S_R) \tag{1}$$

$\mathrm{Gini}(S) = 1 - \sum_{k} p_k^2$는 지니 불순도로, $p_k$는 $S$에서 클래스 $k$의 비율이다(한 클래스만 있으면 0). $S_L$, $S_R$는 분할로 생기는 왼쪽·오른쪽 자식, $n_L$, $n_R$는 그 표본 수이다. 변수 $j$의 최적 분할을 $s_j^{\ast}$, 그 이득을 $G_j = \Delta(j, s_j^{\ast})$라 한다. CART는 $G_j$가 가장 큰 변수의 분할을 고른다.

### B. 제한적 Look-ahead 의사결정나무 (LLDT)

LLDT는 각 노드에서 다음 세 단계로 분할을 고른다.

1. **후보 선정.** $G_j$가 큰 순서로 상위 $K_c = 3$개 변수의 최적 분할 $c_1, c_2, c_3$을 후보로 둔다.
2. **자식 평가.** 후보 $c$로 노드를 가상으로 나누고, 두 자식에서 각각 얻을 수 있는 최고 지니 이득 $G_L^{\ast}(c)$, $G_R^{\ast}(c)$를 구한다. 이때 자식에서는 부모 노드의 이득 순위 상위 $q = \min(d, \max(3, \lceil\sqrt{d}\thinspace\rceil))$개 변수만 평가한다($d$는 변수 수). 자식이 최대 깊이에 이르렀거나 최소 표본 조건을 만족하지 못하면 0으로 둔다.
3. **선택.** 식 (2)의 2단계 점수가 가장 큰 후보로 분할한다.

$$\text{Score}(c) = \Delta(c) + \frac{n_L}{n} G_L^{\ast}(c) + \frac{n_R}{n} G_R^{\ast}(c) \tag{2}$$

첫 항은 CART가 보는 현재 이득이고, 나머지 두 항은 그 분할 뒤에 자식에서 한 번 더 나눌 때 얻을 수 있는 이득을 자식 크기로 가중한 것이다. 따라서 식 (2)를 최대화하는 것은 후보 3개와 자식의 변수 $q$개 범위 안에서 깊이 2 하위 트리의 가중 불순도를 최소화하는 것이며, 모든 분할을 비교하는 깊이 2 최적 트리를 찾는 것은 아니다. 2단계 점수가 같으면 현재 이득이 큰 후보를 고른다. 첫 후보 $c_1$이 항상 CART의 선택이므로, 자식 평가가 $c_1$을 지지하면 CART와 같은 분할이 된다.

**계산 예시.** OpenML 1462 데이터셋(1,372개, 변수 4개)의 루트 노드에서 $q = 3$이며 후보는 Table 2와 같다.

**Table 2. OpenML 1462 루트 노드의 LLDT 계산 (각 항은 반올림 값)**

| 후보 | 현재 이득 $\Delta$ | 자식 크기 | $G_L^{\ast}$, $G_R^{\ast}$ | 2단계 점수 |
|---|---|---|---|---|
| $c_1$: V1 < 0.320 | **0.247** | 657 / 715 | 0.147, 0.053 | 0.247 + 0.070 + 0.028 ≈ 0.345 |
| $c_2$: V2 < 5.161 | 0.117 | 932 / 440 | 0.288, 0.160 | 0.117 + 0.195 + 0.051 ≈ **0.363** |
| $c_3$: V3 < 8.683 | 0.047 | 1,272 / 100 | 0.222, 0.010 | 0.047 + 0.206 + 0.001 ≈ 0.253 |

CART는 현재 이득이 가장 큰 V1을 고른다. LLDT는 V2로 나누면 현재 이득은 절반 이하지만 두 자식이 각각 한 번 더 잘 나뉘어, 두 단계를 합친 불순도 감소가 더 크다고 판단하고 V2를 고른다. 본 실험(깊이 탐색 조건)에서 이 데이터의 LLDT 시험 Macro-F1은 CART보다 0.74%p 높았다.

![CART와 LLDT의 트리 비교](../figures/cart_vs_lldt_tree.png)

**Figure 2.** OpenML 1462에서 깊이 3으로 고정하여 학습한 CART(왼쪽)와 LLDT(오른쪽). 노드는 분할 규칙과 표본 수, 잎은 다수 클래스(C1, C2)와 그 비율이다. 교차검증 Macro-F1은 층화 5-fold × seed 3개의 평균이다.

루트를 바꾼 효과는 트리 전체에서 나타난다(Figure 2). CART는 V1로 먼저 나눈 뒤 V1을 다시 세 번 쓰고도 잎 8개에서 학습 표본 84개를 틀렸다. LLDT는 V2로 먼저 나누어 두 자식이 V3과 V1로 깔끔하게 갈리도록 하였고, 같은 잎 8개로 35개만 틀렸다. 교차검증 Macro-F1도 0.935에서 0.965로 높아져, 같은 크기에서 더 나은 구조를 찾았다.

**비용.** CART의 노드 비용은 $O(dn\log n)$이다. LLDT는 후보 $K_c$개마다 두 자식에서 $q$개 변수를 평가하므로 노드마다 $O(K_c\thinspace q\thinspace n\log n)$, 즉 $O(3\sqrt{d}\thinspace n\log n)$이 추가된다. 변수가 많을수록 상대 비용은 작아진다. 후보를 제한하지 않은 한 단계 Look-ahead [7]는 $d$개 후보마다 자식에서 $d$개 변수를 평가하므로 $O(d^2 n\log n)$이 추가된다. $K_c = 3$과 $q \approx \sqrt{d}$는 학습 시간 중앙값이 CART의 2배를 넘지 않도록 정한 값이다. $q$는 Random Forest가 노드마다 보는 변수 수 [12]를 따랐고, 두 값을 바꿔도 유의한 성능 차이는 없었다(VI장).

### C. 변형: 하위 트리 평가와 잎 수 벌점

비용을 더 써서 더 멀리 보는 변형으로, 상위 2개 후보 각각의 아래에 남은 허용 깊이까지 탐욕적 가상 하위 트리를 키워 학습 오분류율이 가장 낮은 후보로 분할하는 RBC_LA를 함께 평가한다(루트와 깊이 1에서만 적용, 후보 순위는 IV장 RBC 점수). 학습 오분류율에 잎 하나당 벌점 $\lambda = 0.001$을 더해, 자라는 중에 불필요한 분할을 하지 않게 한 것을 RBC_LA_Reg라 한다.

---

## IV. 실험 설계 (EXPERIMENTAL SETUP)

**데이터.** 제조·산업 데이터 5종과 일반 분류 데이터 5종(Table 3)으로 모델을 설계하고 예비 비교하였다. 이 가운데 SECOM, Wine Quality, Breast Cancer 3종은 RBC 점수의 계수를 내부 검증으로 고르는 것에, 나머지 7종은 예비 평가에 사용했다. 주 평가에는 OpenML-CC18 [21] 중 수치형 특성만 있고 행 200∼20,000개, 특성 2∼200개인 데이터셋에서 같은 출처의 중복과 앞의 10종과 관련된 데이터를 뺀 26종을 썼다. 데이터셋을 고를 때 모델 성능은 쓰지 않았으며(목록은 [보충자료](supplement.md) Table S1), 같은 특성 벡터가 반복되는 데이터셋은 그룹 단위로 분할하였다. 26종은 모델 설계에는 쓰지 않았지만 최종 모델을 고르는 데 썼다. 따라서 선정된 모델의 확증 검증은 앞의 36종과 겹치지 않는 새 데이터 16종으로 따로 하였다(VIII-E).

**Table 3. 데이터셋 10종 (전처리 후)**

| 데이터셋 | 표본 | 변수 | 양성 비율 |
|---|---|---|---|
| SECOM [22] | 1,567 | 590 | 6.6% |
| Wine Quality [23] | 5,320 | 12 | 37.4% |
| Steel Plates [24] | 1,941 | 27 | 7클래스 |
| Seismic Bumps [25], [26] | 2,584 | 18 | 6.6% |
| Hydraulic [27] | 2,205 | 136 | 49.0% |
| Breast Cancer [28] | 569 | 30 | 37.3% |
| Ionosphere [29] | 351 | 34 | 35.9% |
| Sonar [30] | 208 | 60 | 46.6% |
| QSAR Biodeg. [31] | 1,055 | 41 | 33.7% |
| Diabetic Ret. [32] | 1,151 | 19 | 53.1% |

**비교 모델.** 모든 모델은 같은 구현체에서 분할 선택만 바꾼다. 자체 CART는 같은 조건의 scikit-learn CART와 시험 예측이 97% 이상 같았다(Hydraulic). 확률적 분할 방법은 다음과 같다. **SPT** [6]는 확률 $p$로 분할 후보가 있는 변수 하나와 분할점 하나를 균일하게 무작위로 고르고, $1-p$로 CART처럼 분할한다. **Adaptive SPT**는 1·2위 변수 이득의 상대 차이 $m = (G_{(1)} - G_{(2)})/(G_{(1)} + \varepsilon)$($\varepsilon = 10^{-6}$, 0∼1로 자름)이 작은 노드일수록 탐색 확률 $p_{\text{node}} = p_{\max}(1 - m)$을 높인다. **Selective SPT**는 무작위 분할을 최고 이득의 $\alpha$배 이상인 후보에서만 하고, **ASPT**는 Adaptive SPT의 확률과 이 후보 제한을 함께 쓴다. **ASPT_LLDT**는 ASPT에서 무작위 분할을 하지 않는 노드만 LLDT로 고른다. 분할 점수 정규화로는 자식 크기에 따라 이득을 줄이는 **축소 이득 CART**(강도 $\gamma$)와, 유한 표본에서 지니 이득이 커지는 편향 [17]까지 보정한 점수(RBC)를 쓰는 **RBC-CART**를 둔다(식은 [보충자료](supplement.md) S2). 잎 수 벌점의 대조군으로 같은 $\lambda$로 성장 후 가지치기하는 **CART_Reg**를 둔다. RBC_CART_Reg(RBC-CART + 같은 가지치기), Gini_LA_Reg(후보 순위를 지니 이득으로 매김), RBC_SLA_Reg(가상 하위 트리에서 변수를 선별)는 순위 비교에만 포함하였다. 이 밖에 분할 점수를 부스팅 방식으로 정규화한 **λ-정규화 CART** [19], [20]와 자식 평가 방식을 바꾼 팀 내 변형 **LLDT v2**를 순위 비교에만 포함하였다. 절제 비교용으로, Adaptive SPT의 평균 탐색 확률을 고정 확률로 쓰는 **Matched SPT**와, LLDT와 같은 수의 후보와 자식 변수를 무작위로 고르는 **무작위 후보 Look-ahead**를 둔다. 또 식 (2)로 모든 변수의 최적 분할을 후보로 두고 자식에서 모든 변수를 평가하는 **전체 후보 Look-ahead**(기존 한 단계 Look-ahead [7]를 참고한 자체 구현)와, $K_c$(2, 5)와 $q = \lceil a\sqrt{d}\thinspace\rceil$의 $a$(0.5, 2)를 하나씩 바꾼 LLDT를 26종에서 비교한다.

**프로토콜.** 층화 5-fold 교차검증을 seed 3개(42, 123, 2026)로 반복한다(26종은 그룹 단위 층화). SECOM은 측정 시각 순서를 지키는 전진 분할을 쓴다 [33]. 결측률 50% 초과 변수 제거, 상수 변수 제거, 중앙값 대체는 학습 fold에서만 계산한다(SECOM에서 결측률 기준을 0.3, 0.7, 제거 안 함으로 바꿔도 모델별 Macro-F1 변화는 0.017 이하). 하이퍼파라미터는 학습 fold의 20%를 내부 검증으로 떼어 Macro-F1로 고른다. 모든 모델이 깊이 {3, 5, 8} × 최소 잎 {2, 5, 10}의 9개 조합에서 고르고, 확률적 분할 모델과 축소 이득 CART는 계수 하나($p$ 또는 $p_{\max}$ ∈ {0.1, 0.2, 0.3} [6], $\gamma$ ∈ {0, 1, 5})를 더해 27개 조합에서 고른다. RBC 점수의 계수는 그 가운데 3종의 내부 검증으로, $\alpha$ = 0.8, LLDT의 $K_c$ = 3, RBC_LA의 $K$ = 2, $D$ = 2, $\lambda$ = 0.001은 데이터셋 10종(깊이 5 고정)에서 정한 뒤 고정한다. $\alpha$를 0.6∼0.9로 바꿔도 Selective SPT의 성능 차이는 유의하지 않았다(10종, Friedman p = 0.430). 분할 기준은 VIII-B와 VIII-C를 제외하고 모두 지니이다.

**평가 지표와 통계.** 시험 Macro-F1을 주 지표로 하고, 잎 수, 트리 깊이, 학습 시간, seed 간 표준편차(학습 안정성), 불량 미탐지율(FNR)을 함께 본다. 데이터셋 단위 Wilcoxon 부호 순위 검정과 Friedman 검정 [34]을 쓰고 유의수준은 0.05이다. Look-ahead 계열의 CART 대비 비교 2개(LLDT, RBC_LA)는 실행 전에 분석 계획을 고정하였고, 17개 모델 전체 비교는 탐색적 분석이다. 최종 모델은 26종의 비교 결과로 정하였으므로, 최종 모델의 CART 대비 비교에는 26종에서 비교한 16개 모델 전체에 대한 Bonferroni 보정을 함께 보고한다. 그 밖의 p는 보정 전 값이며, 유의한 차이가 없다는 결과는 동등성이나 비열등성을 뜻하지 않는다. 학습 시간은 선택된 하이퍼파라미터로 최종 모델을 학습한 시간(탐색·전처리 제외)으로, 데이터셋마다 15 run을 합해 모델 간 비를 구하고 그 중앙값을 보고한다. 모든 실험은 같은 서버(AMD Ryzen 9 9950X, 단일 스레드)에서 실행하였다. 코드와 실험 설정은 https://github.com/jmk0925/lldt-decision-tree 에 공개한다.

---

## V. 실험 결과 (RESULTS)

### A. 예측 성능

**Table 4. 독립 데이터셋 26종의 성능과 복잡도 (탐색 조건, 평균 순위는 17개 모델 기준)**

| 모델 | Macro-F1 | 평균 순위 | CART 대비 | 승-패 | p | 잎 수 | 깊이 | 학습 시간 | seed 편차 |
|---|---|---|---|---|---|---|---|---|---|
| **LLDT (제안)** | **0.7415** | **5.4** | **+0.87%p** | 19-7 | <0.001 | 1.15배 | 6.86 | 1.75배 | 0.82 |
| RBC_LA | 0.7364 | 6.7 | +0.35%p | 19-6 | 0.083 | 1.02배 | 6.96 | 1.45배 | 1.15 |
| RBC_LA_Reg | 0.7305 | 9.8 | −0.23%p | 12-14 | 0.408 | 0.45배 | 6.57 | 1.49배 | 0.96 |
| *확률적 분할* | | | | | | | | | |
| SPT | 0.7259 | 12.1 | −0.70%p | 6-20 | 0.011 | 1.08배 | 7.17 | 1.06배 | 1.53 |
| Adaptive SPT | 0.7253 | 11.8 | −0.75%p | 7-19 | <0.001 | 1.08배 | 7.16 | 1.09배 | 1.04 |
| Selective SPT | 0.7342 | 8.7 | +0.14%p | 14-12 | 0.394 | 1.05배 | 7.08 | 1.07배 | 1.03 |
| ASPT | 0.7347 | 8.4 | +0.19%p | 15-11 | 0.303 | 1.02배 | 7.04 | 1.08배 | 0.93 |
| ASPT_LLDT | 0.7406 | 4.9 | +0.77%p | 20-6 | 0.003 | 1.12배 | 6.99 | 1.71배 | 1.11 |
| *기존 방법* | | | | | | | | | |
| CART | 0.7328 | 9.2 | — | — | — | 1배 | 7.03 | 1배 | 1.00 |
| 축소 이득 CART | 0.7341 | 8.2 | +0.12%p | 17-9 | 0.067 | 1.04배 | 7.01 | 1.12배 | 1.14 |
| CART_Reg | 0.7281 | 11.5 | −0.47%p | 10-16 | 0.099 | 0.48배 | 6.57 | 0.77배 | 0.95 |

17개 모델 중 주요 11개만 표에 실었다. CART 대비 Macro-F1은 데이터셋별 차이의 평균, 잎 수와 학습 시간은 CART 대비 데이터셋별 중앙값, 깊이는 실제 트리 깊이의 평균, seed 편차는 데이터셋별 seed 간 Macro-F1 표준편차의 평균(%p)이다. p는 보정 전 Wilcoxon 값이며, 승-패의 합이 데이터셋 수보다 작으면 나머지는 데이터셋 평균이 같은 동률이다(이하 Table 동일).

RQ2의 성능부터 보면, 17개 모델의 순위 차이는 유의하였다(Friedman p < 0.001). LLDT는 CART보다 0.87%p 높았고(95% bootstrap 신뢰구간 [+0.42, +1.32]%p, 데이터셋별 차이의 중앙값 +1.17%p), 16개 모델 전체로 보정해도 p = 0.015로 유의하였다. 보정 후 유의하게 높은 모델은 LLDT와 ASPT_LLDT(p = 0.043)뿐이었고, Adaptive SPT는 유의하게 낮았다(p = 0.008). ASPT_LLDT도 CART보다 높았지만 LLDT보다 높지는 않았다(Table 7). 데이터셋별로 보면 LLDT는 26종 중 19종에서 높았고, 낮아진 7종의 하락은 최대 1.12%p였다(Figure 3).

![데이터셋별 LLDT와 CART의 차이](../figures/lldt_vs_cart_by_dataset.png)

**Figure 3.** 독립 데이터셋 26종에서 CART의 시험 Macro-F1(가로)과 LLDT와 CART의 차이(세로, %p). 점 하나가 데이터셋 하나이며(15 run 평균, 깊이·최소 잎 탐색 조건), 원은 이진 분류, 삼각형은 다중 클래스이다. 초록은 LLDT가 높은 데이터셋, 점선은 평균 차이이다.

**설계 데이터 10종.** 계수를 정하는 데 쓴 데이터셋 10종에서도 같은 조건으로 17개 모델을 비교하였다(Table 5).

**Table 5. 데이터셋 10종의 시험 Macro-F1 (탐색 조건, 평균 순위는 17개 모델 기준)**

| 모델 | 10종 평균 | 평가 7종 평균 | 평균 순위 | CART 대비 | 승-패 | p | 잎 수 |
|---|---|---|---|---|---|---|---|
| LLDT (제안) | 0.7391 | 0.7502 | 9.4 | −0.12%p | 5-5 | 0.695 | 1.01배 |
| SPT | 0.7349 | 0.7485 | 12.7 | −0.54%p | 3-7 | 0.193 | 1.16배 |
| Adaptive SPT | 0.7368 | 0.7520 | 10.9 | −0.34%p | 4-6 | 0.432 | 1.13배 |
| ASPT | 0.7381 | 0.7516 | 11.0 | −0.22%p | 2-8 | 0.232 | 1.06배 |
| CART | 0.7403 | 0.7544 | 10.3 | — | — | — | 1 |
| RBC-CART | **0.7459** | **0.7590** | 7.3 | +0.56%p | 7-3 | 0.160 | 1.15배 |

10종에서는 17개 모델의 차이가 유의하지 않았고(Friedman p = 0.113), Table 5의 모든 모델이 CART와 유의한 차이가 없었다.

**깊이 제약.** 깊이를 5, 최소 잎을 2로 고정한 조건에서도 독립 26종을 비교하였다(Table 6).

**Table 6. 깊이를 5로 고정했을 때와 탐색했을 때의 비교 (독립 26종, CART 대비 Macro-F1)**

| 모델 | 깊이 5·최소 잎 2 고정 | 탐색 조건 |
|---|---|---|
| CART (평균) | 0.6859 | 0.7328 |
| LLDT | +2.60%p (23-3) | +0.87%p (19-7) |

깊이를 5로 고정하면 CART의 평균이 4.7%p 낮아지고 LLDT의 이득은 +2.60%p로 커졌다(Table 6).

### B. 복잡도 · 비용 · 안정성

RQ3의 대가를 보면, Table 4의 오른쪽 열에서 LLDT의 실제 트리 깊이는 CART와 비슷하였고(6.86 vs 7.03), 깊이 8을 고른 비율도 비슷하였다(LLDT 69%, CART 74%). 잎 수는 1.15배로 조금 많았다. seed 간 편차는 CART보다 작았지만(0.82 vs 1.00%p, 14/26 데이터셋) 유의하지 않았고(p = 0.394), 고정 확률 SPT는 CART보다 유의하게 컸다(p = 0.010). 학습 시간은 데이터셋별 중앙값 1.75배(최대 2.41배, 26종 중 4종이 2배 초과)로, 추가 비용은 자식 평가에서 온다.

---

## VI. 절제 연구 (ABLATION STUDY)

개선이 자식 노드의 이득을 고려한 데서 왔는지(RQ2) 보기 위해 한 요소씩 바꾼 두 모델을 비교하였다(Table 7). 자식 항을 빼면 LLDT의 점수는 현재 이득만 남아 CART와 같은 분할을 고르므로, CART 대비 비교(Table 4)가 곧 같은 조건에서 Look-ahead만 켜고 끈 비교이다.

**Table 7. 구성 요소별 비교 (시험 Macro-F1 차이)**

| 비교 | 바뀐 요소 | 조건 | 차이 | 승-패 | p |
|---|---|---|---|---|---|
| LLDT vs ASPT | 후보를 자식 이득으로 선택 (확률적 선택 대신) | 26종 | +0.68%p | 17-9 | 0.020 |
| ASPT_LLDT vs LLDT | 무작위 분할 추가 | 26종 | −0.10%p | 9-17 | 0.340 |
| LLDT $K_c$ 2·5, $a$ 0.5·2 vs 기본 | 후보·자식 변수 수 | 26종 | −0.23∼+0.05%p | 10-16∼14-12 | ≥ 0.380 |
| LLDT vs 무작위 후보 Look-ahead | 이득 상위 후보 (무작위 대신) | 평가 7종 | −0.07%p | 2-5 | 0.578 |
| ASPT vs Adaptive SPT | 탐색 후보 제한 | 26종 | +0.94%p | 20-6 | <0.001 |
| Selective SPT vs SPT | 탐색 후보 제한 | 26종 | +0.84%p | 20-6 | 0.002 |
| Adaptive SPT vs SPT | 노드별 탐색 확률 | 26종 | −0.05%p | 15-11 | 0.960 |
| Adaptive vs Matched SPT | 노드별 확률 (평균 같음) | 10종, 깊이 5 | +0.23%p | 3/10 | 1.000 |
| SPT $p$ = 0.5 / 0.7 / 1.0 vs CART | 탐색 확률 증가 | 평가 7종 | −3.68 / −6.32 / −15.46%p | 각 0-7 | 각 0.016 |
| Selective $p$ = 0.5 / 1.0 vs CART | 탐색 확률 증가 (후보 제한) | 평가 7종 | −0.88 / −0.57%p | 1-6 / 2-5 | 0.047 / 0.469 |

**후보를 고르는 기준.** LLDT와 ASPT는 모두 이득이 높은 소수의 후보 가운데서 CART와 다른 분할을 고를 수 있다. 주된 차이는 고르는 기준이며(후보 범위도 일부 다름), 자식의 이득으로 고른 LLDT가 확률적으로 고른 ASPT보다 0.68%p 높았다. 여기에 무작위 분할을 다시 섞으면(ASPT_LLDT) 이득이 없었다. 후보를 무작위로 뽑아도 유의한 차이가 없어(평가 7종), 후보를 줄인 것은 주로 비용을 줄이는 역할로 보인다. 후보 범위를 같게 두고 제한만 하나씩 바꾼 비교는 VIII-A에 있다.

**후보와 평가 변수의 제한.** 전체 후보 Look-ahead는 LLDT와 Macro-F1에서 유의한 차이가 없었고 잎 수도 비슷하였지만, 학습 시간은 CART의 중앙값 15.3배(LLDT 1.75배; 데이터셋별 LLDT 대비 중앙값 9.4배), 장비와 무관한 분할 평가 수는 18.5배(LLDT 1.66배)였다. $K_c$와 $a$를 바꿔도 유의한 차이가 없어(Table 7), 실험 범위에서 제한은 유의한 성능 차이 없이 계산 비용을 줄였다.

**무작위 탐색의 양과 범위.** 탐색 확률을 노드별로 배분하거나 0.5∼1.0으로 높여도 이득이 없었고, 탐색 후보를 최고 이득에 가까운 분할로 제한하면 손해는 0.8∼0.9%p 줄었지만 CART를 넘지는 못했다.

---

## VII. 논의 (DISCUSSION)

현재 노드의 최적 분할이 전체 트리에서는 최선이 아닌 경우가 어디서 나타나는지(RQ1), 무작위 분할은 왜 이를 고치지 못하는지, 얼마나 멀리 보아야 하는지, 그리고 그 결과가 해석이 필요한 제조 현장에 어떤 의미가 있는지를 앞의 결과에 비추어 해석한다.

**A. 현재 노드의 최적 분할은 전체 트리에서도 최적인가.** RQ1을 보려고 독립 26종에서 LLDT와 확률적 분할 모델 4종의 트리를 같은 fold의 CART 트리와 노드 단위로 비교하였다(Table 8). LLDT는 77%의 run에서 루트나 깊이 1부터 CART와 달랐고, 분할 노드 가운데 CART와 같은 노드는 13%뿐이었다. 루트부터 달라진 167개 run은 CART보다 평균 1.27%p 높았고 74%가 CART를 앞섰다. 같은 루트 변경이 확률적 분할 모델에서는 평균 −0.03%p, CART를 앞선 비율 47%였다. 즉 CART가 현재 노드에서 고른 최적 분할이 전체 트리에서는 최선이 아닌 경우가 적지 않았고(II장의 40%), 이를 자식의 결과로 판단해 바꾸면 이득이 되는 경우가 많았다.

**Table 8. CART와 처음 달라진 깊이별 성능 (독립 26종, 모델별 385 run)**

| 처음 달라진 깊이 | LLDT run | LLDT−CART | 높은 run | 확률적 4종 run | 확률적−CART | 높은 run |
|---|---|---|---|---|---|---|
| 루트 | 167 | +1.27%p | 74% | 209 | −0.03%p | 47% |
| 깊이 1 | 128 | +0.60%p | 53% | 426 | −0.51%p | 44% |
| 깊이 2 | 77 | +0.69%p | 64% | 427 | −0.27%p | 37% |
| 깊이 3 이상 | 8 | −1.26%p | 25% | 430 | −0.25%p | 32% |

트리는 각 run의 fold·전처리·선택된 하이퍼파라미터·모델 seed로 다시 학습하였고, 시험 Macro-F1이 서버 결과와 일치한 385 run만 썼다(oml_1462 seed 42의 5개 fold는 분할 파일 차이로 일치하지 않아 제외). 같은 경로 위치의 CART 노드와 변수·임계값이 같으면 같은 분할로 보았으며, 이 노드 단위 비교는 사후 탐색적 분석이다. 끝까지 CART와 같은 run(LLDT 5개, 4종 48개)은 생략하였고, "높은 run"은 CART보다 높은 run의 비율이다.

데이터 특성으로 보면, LLDT의 이득은 클래스 수(Spearman ρ = 0.41, p = 0.038)와 변수 수(ρ = 0.44, p = 0.024)가 많을수록 컸다. 다중 클래스 12종에서 평균 +1.17%p(9종 개선), 이진 14종에서 +0.62%p였고(Figure 3), 변수 30개 이상인 11종에서는 10종이 개선되었다(평균 +1.58%p). 이진 14종 안에서는 변수 수와 이득의 상관이 없었고(ρ = 0.08), 설계 데이터 10종 가운데 9종이 이진이었던 것이 10종에서 효과가 없었던 한 이유일 수 있다. 다만 클래스 수와 변수 수가 서로 상관되어 있어(ρ = 0.34), 한 요소만 바꾼 실험을 VIII-D에 따로 정리하였다.

**B. 무작위 분할은 왜 근시안성을 줄이지 못하였나.** 고정 확률 SPT는 26종에서 CART보다 낮았는데(6승 20패), 이는 원연구에서 단일 트리의 개선이 데이터에 따라 달랐던 결과 [6]와 같은 방향이다. 이유는 위치와 판단 두 가지이다. 첫째, 무작위 분할은 노드마다 같은 확률로 일어나므로 노드가 많은 아래쪽에 몰렸고(깊이 4 이상 약 65%, 루트 2%, Figure 1), 근시안성의 영향이 큰 위쪽 분할은 거의 바꾸지 못하였다. 둘째, 위쪽 분할을 바꾼 경우에도 그 분할이 이로운지 가리지 않았다. 루트나 깊이 1이 바뀐 233개 run 가운데 CART보다 나은 것은 40%였고 평균은 낮아졌다(II장). 탐색 확률을 0.5 이상으로 높여도 성능은 오히려 떨어졌다(Table 7). 어디서 탐색할지를 노드 통계로 정하려 한 Adaptive SPT도 효과가 없었다. 이득 차이, 불순도, 깊이, 표본 수 등 노드 특성 11개로 Look-ahead가 유익한 노드를 가려내는 판별력도 최대 AUC 0.58에 그쳤다. 즉 어떤 분할이 이로운지는 실제로 나누어 본 뒤에야 드러나며, 무작위성이 부족했던 것이 아니라 고를 근거가 없었던 것이 문제였음을 시사한다(두 모델의 후보 범위가 일부 달라 기준만의 효과로 단정하지는 않는다).

**C. 얼마나 멀리 보아야 하는가.** 남은 깊이까지 하위 트리를 키워 비교한 RBC_LA는 같은 점수의 탐욕적 트리(RBC-CART)보다 0.24%p 높았지만 유의하지 않았고(p = 0.269), 평균도 LLDT보다 낮았다(Table 4). 후보 점수와 평가 레벨 등도 달라 깊이만의 효과로 단정하기는 어렵지만, 한 단계 더 보는 것이 항상 낫지는 않다는 보고 [7]와 맞는 결과이다.

**D. 해석성과 제조 적용.** LLDT는 깊이가 CART와 비슷하지만 잎 수가 1.15배로 늘어 해석 부담이 다소 커질 수 있다. 더 작은 트리가 필요하면 RBC_LA_Reg로 잎을 절반 이하로 줄일 수 있다. 한편 불량이 드문 SECOM과 Seismic Bumps에서는 모든 단일 트리의 FNR이 0.90 이상이었다. 내부 검증으로 판정 임계값을 조정하면 Seismic Bumps는 0.81∼0.85로 줄었지만 SECOM은 0.95 이상으로 남아, SECOM은 현재 변수로 불량을 구분하기 어렵다. 따라서 제조 현장에는 비용 민감 학습이나 변수 보강이 함께 필요하다.

---

## VIII. 추가 검증 (ADDITIONAL VALIDATION)

LLDT의 어떤 구성 요소가 효과를 내는지, 어떤 조건에서 유용한지 확인하려고 추가 실험을 하였다. 절차는 IV장과 같고, E절의 새 데이터 검증만 실행 전에 가설과 검정을 고정한 확증 분석이며 나머지는 탐색적 분석이다.

**A. 구성 요소 분리.** VI장의 LLDT와 ASPT 비교는 후보를 고르는 기준 외에 후보 범위도 달라 기준만의 효과로 보기 어려웠다. 그래서 같은 구현에서 부모 후보 제한($K_c = 3$)과 자식 변수 제한($q \approx \sqrt{d}$)만 하나씩 켜고 끈 모델을 독립 26종에서 비교하였다(Table 9).

**Table 9. 부모 후보 제한과 자식 변수 제한의 분리 (독립 26종)**

| 모델 | 부모 후보 | 자식 변수 | CART 대비 Macro-F1 | 분할 평가 수 (CART 대비) | 학습 시간 (LLDT 대비) |
|---|---|---|---|---|---|
| 전체 Look-ahead | 전체 | 전체 | +0.84%p (p = 0.059) | 18.5배 | 9.4배 |
| 부모 후보만 제한 | 3개 | 전체 | +0.80%p (p = 0.012) | 3.5배 | 1.8배 |
| 자식 변수만 제한 | 전체 | √d개 | +0.92%p (p = 0.031) | 6.3배 | 3.6배 |
| LLDT | 3개 | √d개 | +0.87%p (p < 0.001) | 1.7배 | 1.0배 |

p는 CART 대비 Wilcoxon 부호 순위 검정(보정 전)이고, 분할 평가 수와 학습 시간은 데이터셋별 중앙값이다.

네 모델은 모두 평균이 CART보다 0.80∼0.92%p 높았고, 전체 Look-ahead와 두 부분 제한 모델의 차이는 0.1%p 이내였다(부모만 −0.05%p, p = 0.745; 자식만 +0.08%p, p = 0.842). 네 모델의 공통점은 자식의 이득을 본다는 것이므로 개선이 이 요소와 관련된 것으로 보인다. 다만 전체 Look-ahead와 CART의 차이는 유의하지 않아(p = 0.059) 원인으로 단정하지는 않는다. 학습 시간은 LLDT 대비 9.4배에서 부모 후보만 제한하면 1.8배, 자식 변수만 제한하면 3.6배로 줄었고, 둘을 함께 쓸 때 가장 짧았다. LLDT와 전체 Look-ahead의 차이는 +0.03%p(90% CI [−0.45, +0.51])로, 동등성 검정(TOST)에서 ±1%p 한계로는 동등하였지만(p < 0.001) ±0.5%p로 좁히면 확인되지 않았다(p = 0.053). 이 한계는 결과를 본 뒤 정한 것이다.

**B. 최신 Look-ahead 방법과의 비교.** 최근의 Look-ahead 트리인 SPLIT [14]의 빠른 변형인 LicketySPLIT을 저자 측 패키지 licketysplit 0.2.1로 독립 26종에서 같은 절차로 평가하였다(Table 10). LicketySPLIT은 연속 변수를 학습 데이터에서만 만든 GBDT 기준값으로 이진화한 뒤 오분류와 잎 수 벌점의 합을 목적식으로 탐색하며, 최대 깊이 {3, 5, 8}과 잎 수 벌점 {0.001, 0.005, 0.01}을 탐색하였다.

**Table 10. LicketySPLIT과의 비교 (독립 26종)**

| 모델 | Macro-F1 평균 | CART 대비 (26종) | 이진 14종 | 다중 클래스 12종 | 잎 수 (CART 대비) | 학습 시간 (LLDT 대비) |
|---|---|---|---|---|---|---|
| CART | 0.7328 | — | — | — | 1배 | — |
| LLDT | 0.7415 | +0.87%p (19-7) | +0.62%p | +1.17%p | 1.15배 | 1배 |
| LicketySPLIT | 0.7452 | +1.24%p (21-5) | +0.66%p | +1.92%p | 0.52배 | 8.7배 |

LicketySPLIT은 CART보다 1.24%p 높았고(p = 0.009), LLDT보다도 평균 0.37%p 높았지만 유의한 차이는 아니었다(p = 0.303). 잎 수는 CART의 0.52배로 LLDT(1.15배)보다 적었으나, 학습 시간은 LLDT의 중앙값 8.7배였다(구현 언어, 이진화 과정, 목적함수가 달라 알고리즘 자체의 속도 차이로 해석할 수는 없다). 작은 트리가 중요하면 LicketySPLIT이, CART의 틀에서 적은 추가 비용으로 성능을 높이려면 LLDT가 적합하다.

**C. 불순도 지표.** 불순도를 엔트로피로 바꿔도 LLDT는 CART보다 높았지만 차이는 +0.53%p(17승 9패, p = 0.071)로 지니(+0.87%p)보다 작고 유의하지 않았다. 두 지표의 개선 폭을 직접 비교한 차이도 유의하지 않았다(p = 0.059).

**D. 효과가 나타나는 조건.** 같은 데이터에서 한 요소만 바꾸면, LLDT의 이득은 다중 클래스 12종을 두 묶음으로 합쳤을 때 +1.17%p에서 +0.34%p로(p = 0.064), 변수 30개 이상인 11종에서 변수를 16개만 남겼을 때 +1.58%p에서 +0.74%p로(p = 0.240) 줄었다. 평균 이득이 감소하는 경향을 관찰하였으나 통계적으로 유의하지 않았고, 문제의 난이도와 정보량도 함께 바뀌므로 인과 효과로 해석하지 않는다.

**E. 새 독립 데이터 검증.** X장 첫째 한계(26종 결과를 보고 모델을 정함)를 확인하려고, 설계와 선정에 쓰지 않은 Grinsztajn 외 [1]의 수치형 분류 벤치마크 16종 전체에서 LLDT와 CART를 다시 비교하였다. 실행 전에 가설(LLDT > CART), 검정(단측 Wilcoxon, α = 0.05), 표본 상한(10,000개 초과 시 층화 추출)을 고정하였고, 모델과 설정은 바꾸지 않았다.

**Table 11. 새 독립 데이터 16종의 결과 (실행 전 고정한 확증 분석)**

| 비교 | 평균 차이 | 95% CI | 중앙값 | 승-패 | 단측 p |
|---|---|---|---|---|---|
| LLDT − CART | +0.01%p | [−0.14, +0.17] | −0.05%p | 6-10 | 0.550 |

가설은 지지되지 않았다. 데이터셋별 차이는 −0.60∼+0.73%p로 작았고, 학습 시간은 CART의 1.67배였다. 이 벤치마크는 16종 모두 이진이고 클래스가 균형이며 대부분 변수가 30개 미만으로, D절에서 효과가 작았던 조건과 겹친다. 변수가 많은 jannis(54개)와 Bioresponse(419개)에서는 각각 +0.73%p, +0.28%p였다. 따라서 26종의 개선은 새 데이터에서 재현되지 않았고, LLDT가 일반적으로 CART보다 우수하다고 할 수 없다. 데이터 조건에 따른 설명은 사후 해석이므로 별도의 검증이 필요하다.

---

## IX. 결론 (CONCLUSION)

본 연구는 CART의 근시안적 분할 선택과 전체 후보 Look-ahead의 높은 계산 비용 사이에서, 부모 후보와 자식 변수를 함께 제한한 LLDT를 구성하고 그 효과를 구성 요소별로 검증하였다. LLDT는 77%의 run에서 루트나 깊이 1의 분할을 CART와 다르게 골랐고, 루트를 바꾼 run의 74%가 CART보다 높았다(RQ1). 26종에서 CART보다 Macro-F1이 0.87%p 높았으며 다중 비교 보정 후에도 유의하였다(p = 0.015, RQ2). 깊이는 CART와 비슷하였고 잎 수는 1.15배, 학습 시간은 1.75배였다(RQ3). 두 제한을 함께 쓰면 전체 후보 Look-ahead보다 학습 시간이 9.4배 짧으면서 유의한 성능 차이가 없었다. 최신 LicketySPLIT은 더 작은 트리와 조금 높은 평균 성능을, LLDT는 더 짧은 학습 시간을 보였다.

그러나 실행 전에 가설을 고정한 새 데이터 16종에서는 성능 개선이 재현되지 않았다. 따라서 LLDT는 모든 데이터에서 CART를 대신하는 방법이 아니라, 특정 조건에서 적은 추가 비용으로 성능을 높일 가능성이 있는 절충안으로 해석하는 것이 타당하다.

---

## X. 한계 및 향후 연구 (FUTURE WORK)

첫째, 최종 모델은 26종의 결과를 보고 정하였고, 이진·균형 데이터로만 이루어진 새 벤치마크 16종에서는 CART와 차이가 없었다(VIII-E). 따라서 26종의 개선 폭은 낙관적일 수 있으며, 이득이 큰 데이터 조건은 아직 가설 수준이다. 둘째, 26종으로는 0.1∼0.3%p의 작은 차이를 확정하기 어렵고, 하이퍼파라미터를 단일 검증 분할로 골라 작은 데이터에서는 선택의 변동이 컸다. 셋째, 최적 트리 [9]∼[11]와는 비교하지 않았다.

향후에는 다중 클래스와 변수가 많은 새 데이터에서 LLDT의 효과를 다시 검증하고, 2단계 점수에 오분류 비용을 반영하여 불량이 드문 제조 데이터로 확장한다. 또 잎 수 벌점을 더한 LLDT와, LLDT를 기본 학습기로 쓰는 앙상블을 검토할 수 있다.

---

## 참고문헌 (REFERENCES)

[1] L. Grinsztajn, E. Oyallon, and G. Varoquaux, "Why do tree-based models still outperform deep learning on typical tabular data?" in *Proc. NeurIPS*, 2022, pp. 507–520.

[2] R. Shwartz-Ziv and A. Armon, "Tabular data: Deep learning is not all you need," *Inf. Fusion*, vol. 81, pp. 84–90, 2022.

[3] J. R. Quinlan, "Induction of decision trees," *Mach. Learn.*, vol. 1, no. 1, pp. 81–106, 1986.

[4] L. Breiman, J. H. Friedman, R. A. Olshen, and C. J. Stone, *Classification and Regression Trees*. Belmont, CA, USA: Wadsworth, 1984.

[5] L. Hyafil and R. L. Rivest, "Constructing optimal binary decision trees is NP-complete," *Inf. Process. Lett.*, vol. 5, no. 1, pp. 15–17, 1976.

[6] J. Choi, Y. Lee, E. Yun, and G. Lee, "Sparse probabilistic splits for tree ensembles: A tunable regularizer for stable generalization on tabular data," *IEEE Access*, vol. 14, pp. 7430–7442, 2026, doi: 10.1109/ACCESS.2026.3651790.

[7] S. K. Murthy and S. Salzberg, "Lookahead and pathology in decision tree induction," in *Proc. 14th Int. Joint Conf. Artif. Intell. (IJCAI)*, 1995, pp. 1025–1032.

[8] S. Esmeir and S. Markovitch, "Anytime learning of decision trees," *J. Mach. Learn. Res.*, vol. 8, pp. 891–933, 2007.

[9] D. Bertsimas and J. Dunn, "Optimal classification trees," *Mach. Learn.*, vol. 106, no. 7, pp. 1039–1082, 2017.

[10] J. Lin, C. Zhong, D. Hu, C. Rudin, and M. Seltzer, "Generalized and scalable optimal sparse decision trees," in *Proc. 37th Int. Conf. Mach. Learn. (ICML)*, PMLR, vol. 119, 2020, pp. 6150–6160.

[11] E. Demirović, A. Lukina, E. Hebrard, J. Chan, J. Bailey, C. Leckie, K. Ramamohanarao, and P. J. Stuckey, "MurTree: Optimal decision trees via dynamic programming and search," *J. Mach. Learn. Res.*, vol. 23, no. 26, pp. 1–47, 2022.

[12] L. Breiman, "Random forests," *Mach. Learn.*, vol. 45, no. 1, pp. 5–32, 2001.

[13] P. Geurts, D. Ernst, and L. Wehenkel, "Extremely randomized trees," *Mach. Learn.*, vol. 63, no. 1, pp. 3–42, 2006.

[14] V. Babbar, H. McTavish, C. Rudin, and M. Seltzer, "Near-optimal decision trees in a SPLIT second," in *Proc. 42nd Int. Conf. Mach. Learn. (ICML)*, PMLR, vol. 267, 2025, pp. 2114–2175.

[15] T. Vidal and M. Schiffer, "Born-again tree ensembles," in *Proc. 37th Int. Conf. Mach. Learn. (ICML)*, PMLR, vol. 119, 2020, pp. 9743–9753.

[16] W.-Y. Loh and Y.-S. Shih, "Split selection methods for classification trees," *Statist. Sinica*, vol. 7, no. 4, pp. 815–840, 1997.

[17] C. Strobl, A.-L. Boulesteix, and T. Augustin, "Unbiased split selection for classification trees based on the Gini index," *Comput. Statist. Data Anal.*, vol. 52, no. 1, pp. 483–501, 2007, doi: 10.1016/j.csda.2006.12.030.

[18] T. Hothorn, K. Hornik, and A. Zeileis, "Unbiased recursive partitioning: A conditional inference framework," *J. Comput. Graph. Statist.*, vol. 15, no. 3, pp. 651–674, 2006, doi: 10.1198/106186006X133933.

[19] T. Chen and C. Guestrin, "XGBoost: A scalable tree boosting system," in *Proc. 22nd ACM SIGKDD Int. Conf. Knowl. Discov. Data Min.*, 2016, pp. 785–794, doi: 10.1145/2939672.2939785.

[20] G. Ke, Q. Meng, T. Finley, T. Wang, W. Chen, W. Ma, Q. Ye, and T.-Y. Liu, "LightGBM: A highly efficient gradient boosting decision tree," in *Adv. Neural Inf. Process. Syst.*, vol. 30, 2017, pp. 3146–3154.

[21] B. Bischl, G. Casalicchio, M. Feurer, P. Gijsbers, F. Hutter, M. Lang, R. G. Mantovani, J. N. van Rijn, and J. Vanschoren, "OpenML benchmarking suites," in *Proc. NeurIPS Datasets Benchmarks Track*, 2021.

[22] M. McCann and A. Johnston, "SECOM," UCI Machine Learning Repository, 2008, doi: 10.24432/C54305.

[23] P. Cortez, A. Cerdeira, F. Almeida, T. Matos, and J. Reis, "Modeling wine preferences by data mining from physicochemical properties," *Decis. Support Syst.*, vol. 47, no. 4, pp. 547–553, 2009.

[24] M. Buscema, S. Terzi, and W. Tastle, "Steel Plates Faults," UCI Machine Learning Repository, 2010, doi: 10.24432/C5J88N.

[25] M. Sikora and Ł. Wróbel, "Application of rule induction algorithms for analysis of data collected by seismic hazard monitoring systems in coal mines," *Arch. Min. Sci.*, vol. 55, no. 1, pp. 91–114, 2010.

[26] M. Sikora and Ł. Wróbel, "Seismic-bumps," UCI Machine Learning Repository, 2010, doi: 10.24432/C5W902.

[27] N. Helwig, E. Pignanelli, and A. Schütze, "Condition monitoring of a complex hydraulic system using multivariate statistics," in *Proc. IEEE I2MTC*, 2015, pp. 210–215.

[28] W. Wolberg, O. Mangasarian, N. Street, and W. Street, "Breast Cancer Wisconsin (Diagnostic)," UCI Machine Learning Repository, 1993, doi: 10.24432/C5DW2B.

[29] V. G. Sigillito, S. P. Wing, L. V. Hutton, and K. B. Baker, "Classification of radar returns from the ionosphere using neural networks," *Johns Hopkins APL Tech. Dig.*, vol. 10, pp. 262–266, 1989.

[30] R. P. Gorman and T. J. Sejnowski, "Analysis of hidden units in a layered network trained to classify sonar targets," *Neural Netw.*, vol. 1, no. 1, pp. 75–89, 1988.

[31] K. Mansouri, T. Ringsted, D. Ballabio, R. Todeschini, and V. Consonni, "Quantitative structure–activity relationship models for ready biodegradability of chemicals," *J. Chem. Inf. Model.*, vol. 53, no. 4, pp. 867–878, 2013.

[32] B. Antal and A. Hajdu, "An ensemble-based system for automatic screening of diabetic retinopathy," *Knowl.-Based Syst.*, vol. 60, pp. 20–27, 2014.

[33] C. Bergmeir and J. M. Benítez, "On the use of cross-validation for time series predictor evaluation," *Inf. Sci.*, vol. 191, pp. 192–213, 2012.

[34] J. Demšar, "Statistical comparisons of classifiers over multiple data sets," *J. Mach. Learn. Res.*, vol. 7, pp. 1–30, 2006.
