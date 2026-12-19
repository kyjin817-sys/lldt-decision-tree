# 트리 구조 비교: LLDT와 확률적 분할 4종 (독립 26종)

논문 VII-A(Table 8)의 근거임. 2026-12-17.

- 대상: exp_all_search_ind_a(cart, spt, adaptive_spt, selective_spt), _b(aspt), _c(lldt)
- 방법: 각 run의 fold·전처리·선택된 하이퍼파라미터·모델 seed로 다시 학습하고, 같은 fold의 CART 트리와 노드 단위로 비교함. "처음 달라진 깊이"는 CART와 다른 분할(무작위 포함)이 처음 나타난 깊이임.
- 재현: 2,310/2,340 run이 서버 시험 Macro-F1과 일치함. 불일치 30개는 oml_1462 seed 42의 5개 fold(모든 모델 동일)로, 로컬 분할 파일 차이로 보고 표 8에서 제외함.
- 실행:
  `PYTHONPATH=src python scripts/tree_compare.py --db <DB>/exp_all_search_ind_a.sqlite --models cart,spt,adaptive_spt,selective_spt --extra <DB>/exp_all_search_ind_b.sqlite:aspt <DB>/exp_all_search_ind_c.sqlite:lldt --config configs/exp_all_search_ind_a.yaml --out <출력 폴더>`

## 결과 (oml_1462 seed 42 제외, 모델별 385 run)
| 처음 달라진 깊이 | LLDT run | LLDT CART 대비 | CART보다 높은 run | 확률적 4종 run | 확률적 CART 대비 | CART보다 높은 run |
|---|---|---|---|---|---|---|
| 루트 | 167 | +1.27%p | 74% | 209 | −0.03%p | 47% |
| 깊이 1 | 128 | +0.60%p | 53% | 426 | −0.51%p | 44% |
| 깊이 2 | 77 | +0.69%p | 64% | 427 | −0.27%p | 37% |
| 깊이 3 이상 | 8 | −1.26%p | 25% | 430 | −0.25%p | 32% |
| CART와 같음 | 5 | +1.09%p | 40% | 48 | +0.06%p | 2% |

- LLDT 분할 노드 중 CART와 같은 노드 13%, 루트 또는 깊이 1부터 다른 run 77%임.
- 데이터 특성(26종, 데이터셋 평균 LLDT−CART): 클래스 수 ρ = 0.41(p = 0.038), 변수 수 ρ = 0.44(p = 0.024), 이진 14종 안에서 변수 수 ρ = 0.08. 다중 클래스 12종 +1.17%p, 이진 14종 +0.62%p, 변수 30개 이상 11종 중 10종 개선(+1.58%p).
