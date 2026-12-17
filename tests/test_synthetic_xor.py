import numpy as np
import pytest

from aspt_bench import load_dataset
from aspt_bench.datasets import SYNTHETIC_XOR_CONDITIONS


@pytest.mark.parametrize("name", list(SYNTHETIC_XOR_CONDITIONS))
def test_synthetic_xor_conditions(name):
    ratio, k = SYNTHETIC_XOR_CONDITIONS[name]
    d = load_dataset(name)
    X, y = d.X.to_numpy(), d.y
    assert d.n_samples == 2000 and X.shape[1] == 3 + k
    assert y.mean() == pytest.approx(ratio, abs=1e-3)  # 관측 양성 비율이 조건과 같음
    region = (X[:, 0] > 0) ^ (X[:, 1] > 0)
    assert y[region].mean() == pytest.approx(0.9, abs=0.02)  # XOR 영역에서는 양성이 다수(학습 가능)
    assert y[~region].mean() < 0.5


def test_synthetic_xor_deterministic():
    a = load_dataset("syn_secom_like").X.to_numpy()
    b = load_dataset("syn_secom_like").X.to_numpy()
    assert np.array_equal(a, b)
