# 실험 설정 안내

설정 하나가 실험 하나이며, `./run.sh configs/<이름>.yaml`로 실행한다. 이름 끝의 `_a`, `_b` 등은 같은 실험을 병렬 실행용으로 나눈 묶음이다.

## 논문 결과

| 논문 | 내용 | 설정 |
|---|---|---|
| Table 4 | OpenML 26종, 17개 모델 비교 | `exp_all_search_ind_a` ∼ `_f`, `exp_la_search_ind` |
| Table 5 | 설계 데이터 10종 비교 | `exp_final`, `exp_rbc_final`, `exp_reg_final`, `exp_shrink_final`, `exp_la_search_10_a` ∼ `_c` |
| Table 6 | 깊이 5 고정 조건 | `exp_all_fixed_ind`, `exp_independent_fixed`, `exp_lldt_v2_fixed_ind` |
| Table 7 | 후보 수와 평가 변수 수의 민감도 | `exp_lldt_sens_ind_a`, `_b` |
| Table 9 | 부모 후보 제한과 자식 변수 제한 | `exp_full_la_ind_a` ∼ `_h`, `exp_ablation_limits_ind` |
| Table 10 | LicketySPLIT 비교 | `exp_split_ind`, `exp_split_bin_ind` |
| Table 11 | 새 데이터 16종 검증 | `exp_tabbench_val` |
| VIII-C | 엔트로피 지표 | `exp_entropy_ind` |
| VIII-D | 클래스 수, 변수 수의 효과 | `exp_cls_feat_ind` |

## 그 밖의 설정

- `smoke`: 1∼2분 걸리는 동작 확인용
- `rbc_select`, `reg_select`: 설계 데이터 3종으로 점수 계수를 고른 설정
- `exp2_matched`, `exp_h4`, `exp_highp`: Table 7의 설계 데이터 비교
- `threshold_analysis`: VII-D의 불량 판정 임계값 조정
- `stage1`, `secom_mmr_sensitivity`: 전처리 기준을 정할 때 쓴 설정([DECISIONS](../docs/DECISIONS.md))
- `exp_all_fixed_10`: 설계 데이터 10종의 깊이 5 고정 조건
- `exp_independent`: 26종 첫 평가. 다른 26종 설정이 이 분할·전처리를 따른다
