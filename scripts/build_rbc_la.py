"""팀원의 RBC Look-ahead 최종 노트북에서 모델 코드를 모듈 하나로 조립한다 → src/aspt/rbc_la.py

    python scripts/build_rbc_la.py 06_RBC_Lookahead.ipynb

노트북의 함수·클래스 정의만 원문 그대로 가져온다(알고리즘은 바꾸지 않음). 기반 클래스(SafeTeamCART,
HybridUncertaintyCART, RBCCART)는 같은 Selective v2.5 원본에서 만든 aspt.rbc 에서 가져온다.
공통 실험 환경용 래퍼(맨 아래)만 추가한다. 동결 설정: max_depth 5, min_samples_leaf 2(노트북 TREE_CONFIG).
"""
import ast
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NB = Path(sys.argv[1])
cells = json.loads(NB.read_text(encoding="utf-8"))["cells"]
KEEP = {5: ["LookaheadCART"],
        6: ["count_tree"],
        8: ["mean_path_length"],
        10: ["prune_fixed_tree"],
        12: ["FastLookaheadCART"],
        14: ["generate_candidates_vectorized", "VectorizedLookaheadCART"],
        15: ["VectorizedCART", "VectorizedRBCCART"],
        20: ["ScreenedLookaheadCART"],
        22: ["FloorScreenedLookaheadCART"]}

parts = []
for i, names in KEEP.items():
    code = "".join(cells[i]["source"])
    lines = code.split("\n")
    found = set()
    for node in ast.parse(code).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names:
            start = (node.decorator_list[0].lineno if node.decorator_list else node.lineno) - 1
            parts.append(f"# ---- 노트북 셀 {i}: {node.name}\n" + "\n".join(lines[start:node.end_lineno]))
            found.add(node.name)
    assert found == set(names), (i, set(names) - found)

HEADER = f'''"""
RBC Look-ahead (팀원 최종 노트북 06_RBC_Lookahead.ipynb) — 자동 생성 파일, 직접 고치지 말 것.

scripts/build_rbc_la.py 가 노트북의 함수·클래스 정의를 원문 그대로 조립했다. 노트북 SHA256: {hashlib.sha256(NB.read_bytes()).hexdigest()[:16]}
동결 모델 RBC_SLA_Reg = RBC 후보 순위 + 상위 2레벨 Look-ahead(K=2, Gini rollout) + 리프 벌점 λ=0.001
+ rollout 변수 선별 q = min(d, max(8, ceil(sqrt d))). 트리는 max_depth 5, min_samples_leaf 2 고정.
공통 실험 환경에서는 맨 아래 래퍼를 쓴다.
"""
import copy
import math
import time
from collections import OrderedDict, defaultdict

import numpy as np
import pandas as pd

from aspt.spt import *  # noqa: F401,F403  (노트북 MODEL_NAMESPACE 와 같게 aspt.spt 이름 전체)
from aspt.spt import CART, SPT, SelectiveSPT, gini_impurity
from aspt.rbc import *  # noqa: F401,F403
from aspt.rbc import (SafeTeamCART, HybridUncertaintyCART, RBCCART, generate_candidates_v25,
                      safe_split_midpoint_v25)

TeamCART = CART
# 노트북 셀 14의 별칭 (MODEL_NAMESPACE 에서 가져온 원본 함수)
original_generator = generate_candidates_v25
original_midpoint = safe_split_midpoint_v25
TeamSPT = SPT
TeamSelectiveSPT = SelectiveSPT

TREE_CONFIG = {{
    "max_depth": 5,
    "min_samples_leaf": 2,
    "min_samples_split": 2,
}}

'''

WRAPPERS = '''

# ---------------------------------------------------------------------------
# 공통 실험 환경용 래퍼 (scripts/build_rbc_la.py 가 추가). 노트북 build_ablation_model·fit_ablation_model 과 같은 구성.
# 트리 크기는 노트북 동결 설정(깊이 5, 최소 잎 2)으로 고정된다.
# ---------------------------------------------------------------------------
def _la_common(candidate_score, leaf_lambda, random_state):
    return dict(candidate_score=candidate_score, rollout_score="gini", top_k=2, lookahead_depth=2,
                leaf_lambda=leaf_lambda, batch_size=64, use_candidate_cache=True, use_partial_topk=True,
                max_cache_mb=128, random_state=random_state)


class RBCSLAReg(FloorScreenedLookaheadCART):
    """동결 최종 모델 RBC_SLA_Reg (screening_mode sqrt, 최소 8개 변수)."""

    def __init__(self, candidate_score="rbc", leaf_lambda=0.001, random_state=None):
        super().__init__(**_la_common(candidate_score, leaf_lambda, random_state),
                         min_screen_features=8, screening_mode="sqrt", screening_ratio=1.0)


class RBCLAReg(VectorizedLookaheadCART):
    """선별 없는 Look-ahead (RBC_LA_Reg; candidate_score='gini' 이면 Gini_LA_Reg, leaf_lambda=0 이면 *_LA)."""

    def __init__(self, candidate_score="rbc", leaf_lambda=0.001, random_state=None):
        super().__init__(**_la_common(candidate_score, leaf_lambda, random_state))


class RBCLATunable(RBCLAReg):
    """RBCLAReg 에 깊이·최소 잎을 인자로 받게 한 것 (하이퍼파라미터 탐색 조건용). 알고리즘은 같고,
    노트북 TREE_CONFIG 로 정해지는 트리 크기만 생성 후 덮어쓴다. 기본값(5, 2, 2)이면 RBCLAReg 와 같다."""

    def __init__(self, max_depth=5, min_samples_leaf=2, min_samples_split=2, candidate_score="rbc",
                 leaf_lambda=0.0, random_state=None):
        super().__init__(candidate_score=candidate_score, leaf_lambda=leaf_lambda, random_state=random_state)
        self.max_depth = int(max_depth)
        self.min_samples_leaf = int(min_samples_leaf)
        self.min_samples_split = int(min_samples_split)


class _PrunedMixin:
    """탐욕 트리를 다 키운 뒤 같은 비용 J = E/N + λ·리프 수 로 사후 가지치기 (노트북 fit_ablation_model)."""

    def fit(self, X, y):
        super().fit(X, y)
        if self.leaf_lambda > 0:
            X_arr = np.asarray(X)
            y_arr = np.asarray(y)  # 노트북과 같이 0..K-1 정수 라벨을 그대로 쓴다
            tree, _, leaves = prune_fixed_tree(self.tree_, X_arr, y_arr, len(y_arr), self.n_classes_,
                                               self.leaf_lambda)
            self.tree_ = tree
            nodes, actual_leaves, depth = count_tree(tree)
            assert actual_leaves == leaves
            self.n_nodes_, self.n_leaves_, self.depth_ = nodes, actual_leaves, depth
        return self


class CARTReg(_PrunedMixin, VectorizedCART):
    """CART_Reg: 깊이 5·최소 잎 2 CART + 사후 가지치기."""

    def __init__(self, leaf_lambda=0.001, random_state=None):
        super().__init__(**TREE_CONFIG, batch_size=64, random_state=random_state)
        self.leaf_lambda = float(leaf_lambda)


class RBCCARTReg(_PrunedMixin, VectorizedRBCCART):
    """RBC_CART_Reg: RBC-CART + 사후 가지치기 (leaf_lambda=0 이면 RBC_CART)."""

    def __init__(self, leaf_lambda=0.001, random_state=None):
        super().__init__(batch_size=64, random_state=random_state)
        self.leaf_lambda = float(leaf_lambda)


def _set_size(model, max_depth, min_samples_leaf, min_samples_split):
    model.max_depth = int(max_depth)
    model.min_samples_leaf = int(min_samples_leaf)
    model.min_samples_split = int(min_samples_split)


class RBCSLARegTunable(RBCSLAReg):
    """RBCSLAReg 에 깊이·최소 잎을 인자로 받게 한 것 (탐색 조건용). 기본값(5, 2, 2)이면 RBCSLAReg 와 같다."""

    def __init__(self, max_depth=5, min_samples_leaf=2, min_samples_split=2, candidate_score="rbc",
                 leaf_lambda=0.001, random_state=None):
        super().__init__(candidate_score=candidate_score, leaf_lambda=leaf_lambda, random_state=random_state)
        _set_size(self, max_depth, min_samples_leaf, min_samples_split)


class CARTRegTunable(CARTReg):
    """CARTReg 탐색 조건용. 기본값(5, 2, 2)이면 CARTReg 와 같다."""

    def __init__(self, max_depth=5, min_samples_leaf=2, min_samples_split=2, leaf_lambda=0.001, random_state=None):
        super().__init__(leaf_lambda=leaf_lambda, random_state=random_state)
        _set_size(self, max_depth, min_samples_leaf, min_samples_split)


class RBCCARTRegTunable(RBCCARTReg):
    """RBCCARTReg 탐색 조건용. 기본값(5, 2, 2)이면 RBCCARTReg 와 같다."""

    def __init__(self, max_depth=5, min_samples_leaf=2, min_samples_split=2, leaf_lambda=0.001, random_state=None):
        super().__init__(leaf_lambda=leaf_lambda, random_state=random_state)
        _set_size(self, max_depth, min_samples_leaf, min_samples_split)
'''

out = HEADER + "\n\n".join(parts) + "\n" + WRAPPERS
dst = ROOT / "src" / "aspt" / "rbc_la.py"
dst.write_text(out, encoding="utf-8")
print("wrote", dst, len(out), "chars")
