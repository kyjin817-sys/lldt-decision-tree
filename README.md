# LLDT: 제한적 Look-ahead를 이용한 단일 의사결정나무의 분할 선택

**Split Selection for Single Decision Trees with Limited Look-ahead**

CART는 각 노드에서 지금 불순도를 가장 많이 줄이는 분할을 고른다. 그런데 현재 노드에서 최적인 분할이 트리 전체에서도 최적이라는 보장은 없다. 그렇다고 모든 분할 조합을 탐색하면 계산 비용이 너무 크다.

**LLDT**(Limited Look-ahead Decision Tree)는 Look-ahead의 계산 비용을 줄이면서 분할 선택을 개선하는 것을 목표로 한다. 각 노드에서 이득 상위 3개 후보만 골라, 그 분할로 나눈 두 자식에서 한 번 더 얻을 수 있는 최고 이득까지 더한 점수로 분할을 고른다.

> 연구: 김유진, 정고운, 한지빈 (가천대학교 스마트팩토리전공)
> &nbsp;·&nbsp; 📄 [논문](docs/paper/final.md)
> &nbsp;·&nbsp; 📑 [보충자료](docs/paper/supplement.md)
> &nbsp;·&nbsp; 🖥️ [발표 자료 (PDF)](slides/LLDT_presentation.pdf)

**내 역할**
- 서버 공통 환경 실험 설계·실행 (17개 모델 × 26개 데이터셋 비교, 통계 검정)
- 논문 작성 (최종본)
- 최종 발표 (단독 발표)

<p align="center">
  <img src="docs/figures/cart_vs_lldt_tree.png" width="100%" alt="같은 데이터에서 학습한 CART와 LLDT 트리">
</p>
<p align="center"><sub>같은 데이터(OpenML 1462), 같은 크기(깊이 3, 잎 8개)에서 루트 분할만 달라져도 학습 오분류가 84개에서 35개로 줄어듦</sub></p>

## 방법

$$
\text{Score}(c) = \Delta(c) + \frac{n_L}{n}\thinspace G_L^{*}(c) + \frac{n_R}{n}\thinspace G_R^{*}(c)
$$

- $\Delta(c)$: 분할 후보 $c$의 지니 이득 (CART는 이 항만 씀)
- $G_L^{*}, G_R^{*}$: 왼쪽, 오른쪽 자식에서 한 번 더 나눌 때의 최고 지니 이득
- 탐색 범위 제한
  - 부모 후보: 이득 상위 $K_c = 3$개
  - 자식에서 평가하는 변수: $q = \min(d, \max(3, \lceil\sqrt{d}\thinspace\rceil))$개

후보를 제한하지 않은 기존 한 단계 Look-ahead가 노드마다 $O(d^2 n \log n)$을 더 쓰는 데 비해, LLDT는 $O(3\sqrt{d}\thinspace n \log n)$만 더 쓴다.

## 주요 결과

OpenML-CC18 데이터셋 26종에서 층화 5-fold × seed 3개로 17개 모델을 비교했다.

| 항목 | CART | LLDT |
|---|---:|---:|
| Macro-F1 (평균) | 0.7328 | **0.7415** (+0.87%p) |
| 승패 | | 19승 7패 |
| 유의성 | | p = 0.015 (16개 비교 Bonferroni 보정) |
| 트리 깊이 (평균) | 7.03 | 6.86 |
| 잎 수 (CART 대비 중앙값) | 1배 | 1.15배 |
| 학습 시간 (CART 대비 중앙값) | 1배 | 1.75배 |

<p align="center">
  <img src="docs/figures/lldt_vs_cart_by_dataset.png" width="60%" alt="데이터셋별 LLDT와 CART의 Macro-F1 차이">
</p>

- **현재 최적이 전체 최적은 아님:** LLDT가 CART와 다른 루트를 고른 run의 74%에서 CART보다 성능이 높았다(평균 +1.27%p).
- **최신 방법과 비교:** LicketySPLIT(ICML 2025)은 평균 Macro-F1이 0.37%p 높고 트리가 더 작았지만 성능 차이는 유의하지 않았다(p = 0.303). 학습 시간은 LLDT가 더 짧았다.

### 탐색 범위를 줄이면 무엇이 달라지는가

부모 후보 제한과 자식 변수 제한을 하나씩만 켜서 비교했다. LLDT는 모든 후보를 보는 Look-ahead와 유의한 성능 차이 없이(p = 0.940) 학습 시간이 9.4배 짧았다.

| 모델 | CART 대비 Macro-F1 | 분할 평가 수 (CART 대비) | 학습 시간 (LLDT 대비) |
|---|---:|---:|---:|
| 전체 Look-ahead (제한 없음) | +0.84%p | 18.5배 | 9.4배 |
| 부모 후보만 제한 ($K_c = 3$) | +0.80%p | 3.5배 | 1.8배 |
| 자식 변수만 제한 ($q \approx \sqrt{d}$) | +0.92%p | 6.3배 | 3.6배 |
| **LLDT (둘 다)** | **+0.87%p** | **1.7배** | **1.0배** |

### 적용 범위

26종은 최종 모델을 고르는 데도 썼기 때문에, 실행 전에 가설을 고정하고 새 데이터 16종(모두 이진·균형)에서 다시 확인했다. 여기서는 CART와 차이가 없었다(+0.01%p, 단측 p = 0.550). 따라서 LLDT는 모든 데이터에서 CART를 대신하는 방법이 아니라 성능과 계산 비용 사이의 절충안이며, 이득이 커지는 데이터 조건은 추가 검증이 필요하다.

엔트로피 지표, 데이터 조건별 실험 등 나머지 결과는 [추가 분석](docs/analysis/follow_up/README.md)에, 기존 연구와의 관계는 [선행연구 비교](docs/analysis/prior_work_comparison.md)에 있다.

## 저장소 구조

```
src/aspt/            모델 구현 (LLDT, CART, SPT 계열, RBC 계열, 엔트로피 변형, LicketySPLIT 래퍼)
src/aspt_bench/      공통 실험 환경 (데이터 로드, 분할, 전처리, 지표, 실행기, 보고서)
configs/             실험 설정 (YAML, 논문 표와의 대응은 configs/README.md)
scripts/             그림, 트리 비교, 추가 분석, 데이터 확인 스크립트
data/                분할 인덱스, 해시, 참조 특성 (원본 데이터는 내려받기)
docs/paper/          논문과 보충자료
docs/analysis/       데이터셋별 결과 CSV, 트리 비교 결과, 선행연구 비교, 추가 분석(follow_up/)
docs/figures/        논문 그림
slides/              발표 자료 PDF
tests/               단위 테스트
```

LLDT는 `src/aspt/spt.py`의 `ASPT_LLDT`에서 `p_max = 0`, `parent_k = 3`, `use_lookahead = true`로 둔 모델이다. 비교 모델은 모두 같은 구현체에서 분할 선택만 바꾼다.

## 실행

```bash
pip install -r requirements.txt
bash scripts/download_data.sh                   # 설계용 UCI 데이터 10종 (테스트 일부에 필요)
python3 -m pytest -q                            # 단위 테스트
./run.sh configs/smoke.yaml                     # 1분 내외 동작 확인

./run.sh configs/exp_all_search_ind_c.yaml      # LLDT 포함 주 비교 (모델 전체는 _a ∼ _f)
./run.sh configs/exp_full_la_ind_a.yaml         # 전체 후보 Look-ahead 비교 (_a ∼ _h)
./run.sh configs/exp_lldt_sens_ind_a.yaml       # K_c, q 민감도 (_a, _b)
```

- OpenML 26종은 `sklearn.datasets.fetch_openml`으로 자동으로 내려받는다.
- 결과는 `results/*.sqlite`에 저장되고, `PYTHONPATH=src python3 -m aspt_bench report <DB>`로 표를 만든다.
- 논문 수치는 AMD Ryzen 9 9950X, 단일 스레드 환경에서 얻었다. `run.sh`는 BLAS 스레드를 1로 고정한다.

### 공정성 규칙

- 모든 모델이 같은 fold, 같은 전처리, 같은 하이퍼파라미터 탐색 범위를 쓴다.
- 결측 대체, 상수 열 제거는 학습 fold 통계로만 한다.
- 하이퍼파라미터는 학습 fold의 20%를 떼어 낸 내부 검증으로만 고른다. 시험 fold는 선택에 쓰지 않는다.
- 같은 특성 벡터가 반복되는 데이터셋은 그룹 단위로 분할해 학습·시험 간 중복을 없앴다.

실험 기준과 근거는 [docs/DECISIONS.md](docs/DECISIONS.md)에 있다.

## 참고

- 원본 저장소: [jmk0925/lldt-decision-tree](https://github.com/jmk0925/lldt-decision-tree)
- 비교 대상 SPS: J. Choi, Y. Lee, E. Yun, and G. Lee, "Sparse probabilistic splits for tree ensembles: A tunable regularizer for stable generalization on tabular data," *IEEE Access*, vol. 14, pp. 7430–7442, 2026.
