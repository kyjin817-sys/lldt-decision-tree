import numpy as np
from sklearn.datasets import load_breast_cancer

from aspt.lookahead_random import RandomLookahead
from aspt.spt import ASPT_LLDT, CART

BASE = dict(max_depth=5, min_samples_leaf=2, min_samples_split=2, p_max=0.0, alpha=0.8, epsilon=1e-6,
            gain_tol=1e-12, use_lookahead=True, stop_zero_gain=False)


def _data():
    X, y = load_breast_cancer(return_X_y=True)
    return X.astype(float), y


def test_full_sets_match_lldt():
    # 부모 후보와 자식 변수를 모두 보면 고르는 집합이 같으므로 LLDT와 같은 트리
    X, y = _data()
    a = ASPT_LLDT(**BASE, parent_k=1000, lldt_alpha=1000, random_state=1).fit(X, y)
    b = RandomLookahead(**BASE, parent_k=1000, lldt_alpha=1000, random_state=1).fit(X, y)
    assert np.array_equal(a.predict_proba(X), b.predict_proba(X))


def test_parent_k_one_is_cart():
    X, y = _data()
    c = CART(max_depth=5, min_samples_leaf=2, min_samples_split=2, random_state=1).fit(X, y)
    r = RandomLookahead(**BASE, parent_k=1, lldt_alpha=1.0, random_state=1).fit(X, y)
    assert np.array_equal(c.predict_proba(X), r.predict_proba(X))


def test_same_counts_as_lldt():
    # 노드마다 평가하는 부모 후보 수와 자식 변수 수가 LLDT와 같아야 한다
    X, y = _data()
    a = ASPT_LLDT(**BASE, parent_k=3, lldt_alpha=1.0, random_state=1).fit(X, y)
    b = RandomLookahead(**BASE, parent_k=3, lldt_alpha=1.0, random_state=1).fit(X, y)
    la = [r for r in a.node_logs() if r.get("used_lookahead")]
    lb = [r for r in b.node_logs() if r.get("used_lookahead")]
    assert la and lb
    for r in la + lb:
        assert r["evaluated_candidates"] == 3
    assert {r["child_feature_count"] for r in la} == {r["child_feature_count"] for r in lb}
