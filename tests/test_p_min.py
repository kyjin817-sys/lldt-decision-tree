"""탐색 확률 하한(p_min) 옵션 테스트."""
import numpy as np
import pandas as pd
import pytest

from aspt.spt import ASPT, AdaptiveSPT, calculate_adaptive_probability


def _fr(gains):
    return pd.DataFrame({"gini_gain": sorted(gains, reverse=True)})


def test_formula_default_matches_original():
    fr = _fr([0.30, 0.08, 0.01])
    m = (0.30 - 0.08) / (0.30 + 1e-6)
    assert calculate_adaptive_probability(fr, p_max=0.3) == pytest.approx(0.3 * (1 - m))


def test_formula_with_floor():
    fr = _fr([0.30, 0.08])
    m = (0.30 - 0.08) / (0.30 + 1e-6)
    p = calculate_adaptive_probability(fr, p_max=0.8, p_min=0.5)
    assert p == pytest.approx(0.5 + 0.3 * (1 - m))
    # 이득 차이가 최대여도 하한 아래로 내려가지 않음
    assert calculate_adaptive_probability(_fr([0.30, 0.0]), p_max=0.8, p_min=0.5) == pytest.approx(0.5, abs=1e-4)
    # 변수가 하나뿐이면 하한만 적용
    assert calculate_adaptive_probability(_fr([0.30]), p_max=0.8, p_min=0.5) == 0.5
    assert calculate_adaptive_probability(_fr([0.30]), p_max=0.8) == 0.0


@pytest.mark.parametrize("cls", [AdaptiveSPT, ASPT])
def test_explicit_zero_floor_is_default(cls):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 6))
    y = (X[:, 0] * X[:, 1] > 0).astype(np.int64)
    a = cls(max_depth=5, random_state=3).fit(X, y)
    b = cls(max_depth=5, random_state=3, p_min=0.0).fit(X, y)
    assert np.array_equal(a.predict_proba(X), b.predict_proba(X))


@pytest.mark.parametrize("cls", [AdaptiveSPT, ASPT])
def test_floor_increases_random_splits(cls):
    rng = np.random.default_rng(1)
    X = rng.normal(size=(300, 8))
    y = (X[:, 0] + X[:, 1] > 0).astype(np.int64)
    base = sum(cls(max_depth=6, p_max=0.6, random_state=s).fit(X, y).random_split_count_ for s in range(10))
    floor = sum(cls(max_depth=6, p_max=0.6, p_min=0.5, random_state=s).fit(X, y).random_split_count_ for s in range(10))
    assert floor > base


def test_invalid_floor_rejected():
    with pytest.raises(ValueError):
        AdaptiveSPT(p_min=0.6, p_max=0.5)
    with pytest.raises(ValueError):
        ASPT(p_min=0.6, p_max=0.5)
