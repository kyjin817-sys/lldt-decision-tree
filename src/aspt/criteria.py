"""분할 기준을 엔트로피(정보 이득)로 바꾼 CART와 LLDT.

향후 연구 점검용. aspt.spt 의 클래스는 고치지 않고, 후보 이득 계산(_get_candidates)만
엔트로피로 바꾼 하위 클래스를 둔다. 나머지(후보 정렬, 상위 K_c 후보, 자식 q개 변수,
2단계 점수, 동점 처리, 종료 조건)는 지니 버전과 같다.

    CART_Entropy : CART 와 같고 이득만 엔트로피 감소
    LLDT_Entropy : ASPT_LLDT(p_max=0) 와 같고 현재 이득과 자식 최고 이득 모두 엔트로피 감소

엔트로피는 log2 를 쓴다. 이득의 크기 범위가 지니와 달라도(최대 log2 K) 분할 선택은
같은 기준 안에서의 비교이므로 영향이 없다.
"""

import numpy as np

from aspt.spt import CART, ASPT_LLDT


def entropy_impurity(y):
    if len(y) == 0:
        return 0.0
    _, counts = np.unique(y, return_counts=True)
    p = counts / len(y)
    return float(-np.sum(p * np.log2(p)))


def _row_entropy(counts, n):
    p = counts / n[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(p > 0, p * np.log2(np.where(p > 0, p, 1.0)), 0.0)
    return -np.sum(terms, axis=1)


class _EntropyCandidates:
    """aspt.spt.AdaptiveSPT._get_candidates 와 같은 계산에서 지니만 엔트로피로 바꾼다."""

    def _get_candidates(self, X, y):
        n_samples, n_features = X.shape
        parent = entropy_impurity(y)
        candidates = {}
        for feature in range(n_features):
            order = np.argsort(X[:, feature])
            values = X[order, feature]
            labels = y[order]
            positions = np.arange(1, n_samples)
            valid = (
                (values[:-1] < values[1:])
                & (positions >= self.min_samples_leaf)
                & (n_samples - positions >= self.min_samples_leaf)
            )
            positions = positions[valid]
            if len(positions) == 0:
                continue
            thresholds = (values[positions - 1] + values[positions]) / 2
            # 지니 버전과 같은 임계값 보정(중간값이 왼쪽 값으로 반올림되는 경우)
            thresholds = np.where(thresholds <= values[positions - 1], values[positions], thresholds)
            one_hot = np.eye(self.n_classes_)[labels]
            cumulative = np.cumsum(one_hot, axis=0)
            left_counts = cumulative[positions - 1]
            right_counts = cumulative[-1] - left_counts
            n_left = positions
            n_right = n_samples - positions
            weighted = (
                n_left * _row_entropy(left_counts, n_left)
                + n_right * _row_entropy(right_counts, n_right)
            ) / n_samples
            gains = np.maximum(parent - weighted, 0.0)
            candidates[feature] = {"thresholds": thresholds, "gains": gains}
            self.split_eval_count_ += len(gains)
        return candidates


class CART_Entropy(_EntropyCandidates, CART):
    pass


class LLDT_Entropy(_EntropyCandidates, ASPT_LLDT):
    pass
