"""
RBC Look-ahead (팀원 최종 노트북 06_RBC_Lookahead.ipynb) — 자동 생성 파일, 직접 고치지 말 것.

scripts/build_rbc_la.py 가 노트북의 함수·클래스 정의를 원문 그대로 조립했다. 노트북 SHA256: 041328a76dc4e173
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

TREE_CONFIG = {
    "max_depth": 5,
    "min_samples_leaf": 2,
    "min_samples_split": 2,
}

# ---- 노트북 셀 5: LookaheadCART
class LookaheadCART(HybridUncertaintyCART):

    def __init__(
        self,
        candidate_score="gini",
        rollout_score="gini",
        top_k=3,
        lookahead_depth=2,
        leaf_lambda=0.0,
        random_state=None
    ):

        super().__init__(
            **TREE_CONFIG,
            gamma=5.0,
            eta=1.0,
            beta=0.0,
            kappa=0.0,
            smooth_a=8.0,
            random_state=random_state
        )

        if candidate_score not in ("gini", "rbc"):
            raise ValueError(candidate_score)

        if rollout_score not in ("gini", "rbc"):
            raise ValueError(rollout_score)

        if top_k < 1 or int(top_k) != top_k:
            raise ValueError("Invalid top_k")

        if lookahead_depth < 0:
            raise ValueError("Invalid lookahead_depth")

        if not np.isfinite(leaf_lambda) or leaf_lambda < 0:
            raise ValueError("Invalid leaf_lambda")

        self.candidate_score = candidate_score
        self.rollout_score = rollout_score

        self.top_k = int(top_k)
        self.lookahead_depth = int(lookahead_depth)
        self.leaf_lambda = float(leaf_lambda)

    # --------------------------------------------------------
    # 1. Fit
    # --------------------------------------------------------

    def fit(self, X, y):

        self.n_train_ = len(y)

        self.rollout_calls_ = 0
        self.rollout_nodes_ = 0
        self.rollout_split_evals_ = 0

        self.lookahead_nodes_ = 0
        self.lookahead_candidates_ = 0
        self.lookahead_changed_splits_ = 0

        return super().fit(X, y)

    # --------------------------------------------------------
    # 2. Original stopping rules
    # --------------------------------------------------------

    def _should_stop(self, y, depth):

        return (
            depth >= self.max_depth
            or len(y) < self.min_samples_split
            or len(y) < 2 * self.min_samples_leaf
            or len(np.unique(y)) == 1
        )

    # --------------------------------------------------------
    # 3. Candidate ranking
    # --------------------------------------------------------

    def _rank_candidates(
        self,
        y,
        candidates,
        criterion,
        k
    ):

        if not candidates:
            return []

        if criterion == "rbc":

            scored, _ = (
                self._score_uncertainty_candidates(
                    y, candidates
                )
            )

            score_key = "scores"

        else:

            scored = candidates
            score_key = "gains"

        ranked = []

        for feature, candidate in scored.items():

            scores = candidate[score_key]

            # Top-K within each feature is sufficient
            # for exact global Top-K selection.

            indices = np.argsort(
                -scores,
                kind="stable"
            )[:k]

            for idx in indices:

                ranked.append((
                    float(scores[idx]),
                    int(feature),
                    int(idx),
                    float(candidate["thresholds"][idx]),
                    float(candidate["gains"][idx])
                ))

        ranked.sort(
            key=lambda v: (-v[0], v[1], v[2])
        )

        return ranked[:k]

    # --------------------------------------------------------
    # 4. Temporary leaf cost
    # --------------------------------------------------------

    def _leaf_cost(self, y):

        counts = np.bincount(
            y,
            minlength=self.n_classes_
        )

        errors = len(y) - int(counts.max())

        return errors, 1

    def _objective(self, errors, leaves):

        return (
            errors / self.n_train_
            + self.leaf_lambda * leaves
        )

    # --------------------------------------------------------
    # 5. Greedy rollout
    #
    # Temporary trees are represented by:
    # (classification errors, leaf count)
    #
    # They do not modify final tree node counters.
    # --------------------------------------------------------

    def _rollout(self, X, y, depth):

        self.rollout_nodes_ += 1

        leaf_errors, leaf_count = (
            self._leaf_cost(y)
        )

        if self._should_stop(y, depth):

            return leaf_errors, leaf_count

        before = self.split_eval_count_

        candidates = self._get_candidates(X, y)

        self.rollout_split_evals_ += (
            self.split_eval_count_ - before
        )

        if not candidates:

            return leaf_errors, leaf_count

        ranked = self._rank_candidates(
            y,
            candidates,
            self.rollout_score,
            k=1
        )

        _, feature, _, threshold, _ = ranked[0]

        left = X[:, feature] < threshold
        right = ~left

        assert left.sum() >= self.min_samples_leaf
        assert right.sum() >= self.min_samples_leaf

        e_l, s_l = self._rollout(
            X[left],
            y[left],
            depth + 1
        )

        e_r, s_r = self._rollout(
            X[right],
            y[right],
            depth + 1
        )

        errors = e_l + e_r
        leaves = s_l + s_r

        # Optional complexity-aware stopping.
        # lambda = 0 preserves original growth.

        if self.leaf_lambda > 0:

            if self._objective(
                leaf_errors, 1
            ) <= self._objective(
                errors, leaves
            ):

                return leaf_errors, 1

        return errors, leaves

    # --------------------------------------------------------
    # 6. Evaluate candidate by full rollout
    # --------------------------------------------------------

    def _evaluate_candidate(
        self,
        X,
        y,
        depth,
        candidate
    ):

        self.rollout_calls_ += 1

        _, feature, _, threshold, _ = candidate

        left = X[:, feature] < threshold
        right = ~left

        assert left.sum() >= self.min_samples_leaf
        assert right.sum() >= self.min_samples_leaf

        e_l, s_l = self._rollout(
            X[left],
            y[left],
            depth + 1
        )

        e_r, s_r = self._rollout(
            X[right],
            y[right],
            depth + 1
        )

        errors = e_l + e_r
        leaves = s_l + s_r

        return (
            self._objective(errors, leaves),
            errors,
            leaves
        )

    # --------------------------------------------------------
    # 7. Final recursive tree growth
    # --------------------------------------------------------

    def _grow_tree(self, X, y, depth):

        node_id = self.n_nodes_

        self.n_nodes_ += 1
        self.depth_ = max(self.depth_, depth)

        if self._should_stop(y, depth):

            return self._make_leaf(y)

        before = self.split_eval_count_

        candidates = self._get_candidates(X, y)

        if not candidates:

            return self._make_leaf(y)

        use_lookahead = (
            depth < self.lookahead_depth
            and depth + 1 < self.max_depth
        )

        if use_lookahead:

            ranked = self._rank_candidates(
                y,
                candidates,
                self.candidate_score,
                self.top_k
            )

        else:

            ranked = self._rank_candidates(
                y,
                candidates,
                self.rollout_score,
                k=1
            )

        # Original greedy choice for comparison

        greedy = ranked[0]
        selected = greedy

        selected_objective = None
        greedy_objective = None
        improvement = None

        if use_lookahead:

            self.lookahead_nodes_ += 1
            self.lookahead_candidates_ += len(ranked)

            evaluated = []

            for rank, candidate in enumerate(ranked):

                objective, errors, leaves = (
                    self._evaluate_candidate(
                        X, y, depth, candidate
                    )
                )

                evaluated.append((
                    objective,
                    rank,
                    candidate,
                    errors,
                    leaves
                ))

            greedy_objective = evaluated[0][0]

            evaluated.sort(
                key=lambda v: (v[0], v[1])
            )

            best = evaluated[0]

            selected_objective = best[0]
            selected = best[2]

            improvement = (
                greedy_objective
                - selected_objective
            )

            changed = (
                selected[1:3] != greedy[1:3]
            )

            self.lookahead_changed_splits_ += int(
                changed
            )

        elif self.leaf_lambda > 0:

            selected_objective, _, _ = (
                self._evaluate_candidate(
                    X, y, depth, selected
                )
            )

        # Complexity-aware stopping.
        # Inactive in the initial lambda = 0 test.

        if (
            self.leaf_lambda > 0
            and selected_objective is not None
        ):

            leaf_errors, _ = self._leaf_cost(y)

            leaf_objective = self._objective(
                leaf_errors, 1
            )

            if leaf_objective <= selected_objective:

                return self._make_leaf(y)

        score, feature, idx, threshold, gain = (
            selected
        )

        left = X[:, feature] < threshold
        right = ~left

        assert left.sum() >= self.min_samples_leaf
        assert right.sum() >= self.min_samples_leaf

        raw = candidates[feature]

        assert left.sum() == raw["n_left"][idx]
        assert right.sum() == raw["n_right"][idx]

        # Final tree diagnostics

        self._node_logs.append({
            "node_id": node_id,
            "depth": depth,
            "n_samples": len(y),
            "split_type": (
                "lookahead"
                if use_lookahead
                else "greedy"
            ),
            "selected_feature": feature,
            "selected_threshold": threshold,
            "selected_gain": gain,
            "selected_score": score,
            "candidate_score": self.candidate_score,
            "rollout_score": self.rollout_score,
            "n_left": int(left.sum()),
            "n_right": int(right.sum()),
            "p_node": 0.0,
            "greedy_objective": greedy_objective,
            "selected_objective": selected_objective,
            "lookahead_improvement": improvement,
            "split_eval_count": (
                self.split_eval_count_ - before
            )
        })

        return {
            "is_leaf": False,
            "feature": feature,
            "threshold": threshold,

            "left": self._grow_tree(
                X[left],
                y[left],
                depth + 1
            ),

            "right": self._grow_tree(
                X[right],
                y[right],
                depth + 1
            )
        }

    # --------------------------------------------------------
    # 8. Complexity accounting
    # --------------------------------------------------------

    def complexity(self):

        result = super().complexity()

        result.update({
            "lookahead_nodes":
                self.lookahead_nodes_,

            "lookahead_candidates":
                self.lookahead_candidates_,

            "lookahead_changed_splits":
                self.lookahead_changed_splits_,

            "rollout_calls":
                self.rollout_calls_,

            "rollout_nodes":
                self.rollout_nodes_,

            "rollout_split_evals":
                self.rollout_split_evals_,

            "final_tree_split_evals": (
                self.split_eval_count_
                - self.rollout_split_evals_
            ),

            "total_split_eval_count":
                self.split_eval_count_
        })

        return result

# ---- 노트북 셀 6: count_tree
def count_tree(node, depth=0):

    if node["is_leaf"]:
        return 1, 1, depth

    ln, ll, ld = count_tree(
        node["left"], depth + 1
    )

    rn, rl, rd = count_tree(
        node["right"], depth + 1
    )

    return (
        1 + ln + rn,
        ll + rl,
        max(ld, rd)
    )

# ---- 노트북 셀 8: mean_path_length
def mean_path_length(node, X, depth=0):

    if len(X) == 0:
        return 0

    if node["is_leaf"]:
        return len(X) * depth

    left = (
        X[:, node["feature"]]
        < node["threshold"]
    )

    return (
        mean_path_length(
            node["left"],
            X[left],
            depth + 1
        )
        + mean_path_length(
            node["right"],
            X[~left],
            depth + 1
        )
    )

# ---- 노트북 셀 10: prune_fixed_tree
def prune_fixed_tree(
    node,
    X,
    y,
    n_total,
    n_classes,
    leaf_lambda
):

    counts = np.bincount(
        y,
        minlength=n_classes
    )

    leaf_errors = (
        len(y) - int(counts.max())
    )

    leaf_node = {
        "is_leaf": True,
        "probabilities": counts / len(y)
    }

    leaf_cost = (
        leaf_errors / n_total
        + leaf_lambda
    )

    if node["is_leaf"]:

        return leaf_node, leaf_errors, 1

    feature = node["feature"]
    threshold = node["threshold"]

    left = X[:, feature] < threshold

    assert left.any()
    assert (~left).any()

    left_node, e_l, s_l = prune_fixed_tree(
        node["left"],
        X[left],
        y[left],
        n_total,
        n_classes,
        leaf_lambda
    )

    right_node, e_r, s_r = prune_fixed_tree(
        node["right"],
        X[~left],
        y[~left],
        n_total,
        n_classes,
        leaf_lambda
    )

    errors = e_l + e_r
    leaves = s_l + s_r

    subtree_cost = (
        errors / n_total
        + leaf_lambda * leaves
    )

    if leaf_cost <= subtree_cost:

        return leaf_node, leaf_errors, 1

    return {
        "is_leaf": False,
        "feature": feature,
        "threshold": threshold,
        "left": left_node,
        "right": right_node
    }, errors, leaves

# ---- 노트북 셀 12: FastLookaheadCART
class FastLookaheadCART(LookaheadCART):

    def __init__(
        self,
        use_candidate_cache=True,
        use_partial_topk=True,
        max_cache_mb=128,
        **kwargs
    ):

        super().__init__(**kwargs)

        self.use_candidate_cache = (
            use_candidate_cache
        )

        self.use_partial_topk = (
            use_partial_topk
        )

        self.max_cache_bytes = int(
            max_cache_mb * 1024 ** 2
        )

    # --------------------------------------------------------
    # A. Fit initialization
    # --------------------------------------------------------

    def fit(self, X, y):

        self._candidate_cache = OrderedDict()

        self.cache_bytes_ = 0
        self.cache_peak_bytes_ = 0

        self.cache_hits_ = 0
        self.cache_misses_ = 0
        self.cache_evictions_ = 0

        self.physical_split_evals_ = 0
        self.cache_saved_split_evals_ = 0

        try:

            return super().fit(X, y)

        finally:

            # Do not retain training candidate arrays
            # after fitting.

            self._candidate_cache.clear()
            self.cache_bytes_ = 0

    # --------------------------------------------------------
    # B. Cache key
    #
    # Exact node contents, including row order.
    # Cache is private to one model fit.
    # --------------------------------------------------------

    def _candidate_cache_key(self, X, y):

        X_bytes = np.ascontiguousarray(
            X
        ).tobytes()

        y_bytes = np.ascontiguousarray(
            y
        ).tobytes()

        return (
            X.shape,
            X.dtype.str,
            y.shape,
            y.dtype.str,
            X_bytes,
            y_bytes
        )

    # --------------------------------------------------------
    # C. Estimate stored array memory
    # --------------------------------------------------------

    @staticmethod
    def _candidate_bytes(candidates):

        return sum(
            value.nbytes
            for candidate in candidates.values()
            for value in candidate.values()
            if isinstance(value, np.ndarray)
        )

    # --------------------------------------------------------
    # D. Candidate generation with exact caching
    # --------------------------------------------------------

    def _get_candidates(self, X, y):

        if not self.use_candidate_cache:

            before = self.split_eval_count_

            candidates = super()._get_candidates(
                X, y
            )

            evaluated = (
                self.split_eval_count_ - before
            )

            self.physical_split_evals_ += (
                evaluated
            )

            self.cache_misses_ += 1

            return candidates

        key = self._candidate_cache_key(
            X, y
        )

        if key in self._candidate_cache:

            candidates, evaluated, size = (
                self._candidate_cache[key]
            )

            self._candidate_cache.move_to_end(
                key
            )

            self.cache_hits_ += 1

            # Preserve logical search accounting.
            self.split_eval_count_ += evaluated

            self.cache_saved_split_evals_ += (
                evaluated
            )

            # Copy dictionaries so score-related
            # keys cannot modify cached mappings.

            return {
                feature: dict(candidate)
                for feature, candidate
                in candidates.items()
            }

        self.cache_misses_ += 1

        before = self.split_eval_count_

        candidates = super()._get_candidates(
            X, y
        )

        evaluated = (
            self.split_eval_count_ - before
        )

        self.physical_split_evals_ += evaluated

        size = (
            self._candidate_bytes(candidates)
            + len(key[-2])
            + len(key[-1])
        )

        # Memory-limited LRU cache.

        if size <= self.max_cache_bytes:

            while (
                self._candidate_cache
                and self.cache_bytes_ + size
                > self.max_cache_bytes
            ):

                _, old = (
                    self._candidate_cache
                    .popitem(last=False)
                )

                self.cache_bytes_ -= old[2]
                self.cache_evictions_ += 1

            cached = {
                feature: dict(candidate)
                for feature, candidate
                in candidates.items()
            }

            self._candidate_cache[key] = (
                cached,
                evaluated,
                size
            )

            self.cache_bytes_ += size

            self.cache_peak_bytes_ = max(
                self.cache_peak_bytes_,
                self.cache_bytes_
            )

        return candidates

    # --------------------------------------------------------
    # E. Exact Partial Top-K
    #
    # Preserve original tie-breaking:
    # highest score, lowest feature, lowest index.
    # --------------------------------------------------------

    @staticmethod
    def _partial_indices(scores, k):

        n = len(scores)

        if k == 1:

            return np.array([
                int(np.argmax(scores))
            ])

        if k >= n:

            return np.argsort(
                -scores,
                kind="stable"
            )

        kth_score = np.partition(
            scores,
            n - k
        )[n - k]

        strictly_better = np.flatnonzero(
            scores > kth_score
        )

        tied = np.flatnonzero(
            scores == kth_score
        )

        remaining = k - len(
            strictly_better
        )

        indices = np.concatenate([
            strictly_better,
            tied[:remaining]
        ])

        order = np.lexsort((
            indices,
            -scores[indices]
        ))

        return indices[order]

    # --------------------------------------------------------
    # F. Candidate ranking
    # --------------------------------------------------------

    def _rank_candidates(
        self,
        y,
        candidates,
        criterion,
        k
    ):

        if not self.use_partial_topk:

            return super()._rank_candidates(
                y,
                candidates,
                criterion,
                k
            )

        if not candidates:

            return []

        if criterion == "rbc":

            scored, _ = (
                self._score_uncertainty_candidates(
                    y, candidates
                )
            )

            score_key = "scores"

        else:

            scored = candidates
            score_key = "gains"

        ranked = []

        for feature, candidate in scored.items():

            scores = candidate[score_key]

            indices = self._partial_indices(
                scores,
                k
            )

            for idx in indices:

                ranked.append((
                    float(scores[idx]),
                    int(feature),
                    int(idx),
                    float(
                        candidate["thresholds"][idx]
                    ),
                    float(
                        candidate["gains"][idx]
                    )
                ))

        ranked.sort(
            key=lambda v: (
                -v[0],
                v[1],
                v[2]
            )
        )

        return ranked[:k]

    # --------------------------------------------------------
    # G. Complexity accounting
    # --------------------------------------------------------

    def complexity(self):

        result = super().complexity()

        calls = (
            self.cache_hits_
            + self.cache_misses_
        )

        result.update({

            "physical_split_evals":
                self.physical_split_evals_,

            "cache_saved_split_evals":
                self.cache_saved_split_evals_,

            "cache_hits":
                self.cache_hits_,

            "cache_misses":
                self.cache_misses_,

            "cache_evictions":
                self.cache_evictions_,

            "cache_hit_rate":
                self.cache_hits_ / max(calls, 1),

            "cache_peak_mb":
                self.cache_peak_bytes_ / 1024 ** 2
        })

        return result

# ---- 노트북 셀 14: generate_candidates_vectorized
def generate_candidates_vectorized(
    model,
    X,
    y,
    batch_size=32
):

    n_samples, n_features = X.shape

    candidates = {}

    if n_samples < 2 * model.min_samples_leaf:
        return candidates

    parent_gini = gini_impurity(y)

    eye = np.eye(
        model.n_classes_,
        dtype=np.float64
    )

    positions = np.arange(
        1, n_samples
    )

    valid_size = (
        (positions >= model.min_samples_leaf)
        &
        (
            n_samples - positions
            >= model.min_samples_leaf
        )
    )

    total_counts = np.bincount(
        y,
        minlength=model.n_classes_
    ).astype(np.float64)

    for start in range(
        0, n_features, batch_size
    ):

        end = min(
            start + batch_size,
            n_features
        )

        # Shape: (batch_features, n_samples)

        values = np.ascontiguousarray(
            X[:, start:end].T
        )

        order = np.argsort(
            values,
            axis=1
        )

        sorted_values = np.take_along_axis(
            values,
            order,
            axis=1
        )

        sorted_labels = y[order]

        # Find all valid split positions
        # across the feature batch.

        valid = (
            sorted_values[:, :-1]
            < sorted_values[:, 1:]
        ) & valid_size[None, :]

        feature_idx, pos_idx = np.nonzero(
            valid
        )

        if len(pos_idx) == 0:
            continue

        # Class cumulative counts:
        # (batch_features, n_samples, n_classes)

        one_hot = eye[sorted_labels]

        cumulative = np.cumsum(
            one_hot,
            axis=1
        )

        # Collect valid candidates only.

        n_left = positions[pos_idx]

        n_right = (
            n_samples - n_left
        )

        left_counts = cumulative[
            feature_idx,
            pos_idx
        ]

        right_counts = (
            total_counts[None, :]
            - left_counts
        )

        # Preserve the original arithmetic.

        p_left = (
            left_counts / n_left[:, None]
        )

        p_right = (
            right_counts / n_right[:, None]
        )

        left_gini = (
            1.0
            - np.sum(
                p_left ** 2,
                axis=1
            )
        )

        right_gini = (
            1.0
            - np.sum(
                p_right ** 2,
                axis=1
            )
        )

        weighted_gini = (
            n_left * left_gini
            + n_right * right_gini
        ) / n_samples

        gains = np.maximum(
            parent_gini - weighted_gini,
            0.0
        )

        # Preserve the exact safe midpoint rule.

        thresholds = original_midpoint(
            sorted_values[
                feature_idx,
                pos_idx
            ],
            sorted_values[
                feature_idx,
                pos_idx + 1
            ]
        )

        # Reconstruct original per-feature
        # candidate dictionary format.

        boundaries = np.searchsorted(
            feature_idx,
            np.arange(end - start + 1)
        )

        for j in range(end - start):

            lo = boundaries[j]
            hi = boundaries[j + 1]

            if lo == hi:
                continue

            # Copy arrays so cached entries do not
            # retain unrelated feature-batch arrays.

            candidates[start + j] = {

                "thresholds":
                    thresholds[lo:hi].copy(),

                "gains":
                    gains[lo:hi].copy(),

                "n_left":
                    n_left[lo:hi].copy(),

                "n_right":
                    n_right[lo:hi].copy(),

                "left_counts":
                    left_counts[lo:hi].copy(),

                "right_counts":
                    right_counts[lo:hi].copy()
            }

        model.split_eval_count_ += len(
            gains
        )

    return candidates

# ---- 노트북 셀 14: VectorizedLookaheadCART
class VectorizedLookaheadCART(
    FastLookaheadCART
):

    def __init__(
        self,
        batch_size=32,
        **kwargs
    ):

        super().__init__(**kwargs)

        if int(batch_size) < 1:
            raise ValueError(
                "batch_size must be positive"
            )

        self.batch_size = int(
            batch_size
        )

    def _get_candidates(self, X, y):

        if not self.use_candidate_cache:

            before = self.split_eval_count_

            candidates = (
                generate_candidates_vectorized(
                    self,
                    X,
                    y,
                    batch_size=self.batch_size
                )
            )

            evaluated = (
                self.split_eval_count_ - before
            )

            self.physical_split_evals_ += (
                evaluated
            )

            self.cache_misses_ += 1

            return candidates

        key = self._candidate_cache_key(
            X, y
        )

        if key in self._candidate_cache:

            candidates, evaluated, size = (
                self._candidate_cache[key]
            )

            self._candidate_cache.move_to_end(
                key
            )

            self.cache_hits_ += 1

            self.split_eval_count_ += (
                evaluated
            )

            self.cache_saved_split_evals_ += (
                evaluated
            )

            return {
                feature: dict(candidate)
                for feature, candidate
                in candidates.items()
            }

        self.cache_misses_ += 1

        before = self.split_eval_count_

        candidates = (
            generate_candidates_vectorized(
                self,
                X,
                y,
                batch_size=self.batch_size
            )
        )

        evaluated = (
            self.split_eval_count_ - before
        )

        self.physical_split_evals_ += (
            evaluated
        )

        size = (
            self._candidate_bytes(candidates)
            + len(key[-2])
            + len(key[-1])
        )

        if size <= self.max_cache_bytes:

            while (
                self._candidate_cache
                and self.cache_bytes_ + size
                > self.max_cache_bytes
            ):

                _, old = (
                    self._candidate_cache
                    .popitem(last=False)
                )

                self.cache_bytes_ -= old[2]
                self.cache_evictions_ += 1

            self._candidate_cache[key] = (
                {
                    feature: dict(candidate)
                    for feature, candidate
                    in candidates.items()
                },
                evaluated,
                size
            )

            self.cache_bytes_ += size

            self.cache_peak_bytes_ = max(
                self.cache_peak_bytes_,
                self.cache_bytes_
            )

        return candidates

# ---- 노트북 셀 15: VectorizedCART
class VectorizedCART(SafeTeamCART):

    def __init__(self, batch_size=64, **kwargs):

        super().__init__(**kwargs)

        self.batch_size = int(batch_size)

    def _get_candidates(self, X, y):

        return generate_candidates_vectorized(
            self,
            X,
            y,
            batch_size=self.batch_size
        )

# ---- 노트북 셀 15: VectorizedRBCCART
class VectorizedRBCCART(RBCCART):

    def __init__(
        self,
        batch_size=64,
        random_state=None
    ):

        super().__init__(
            random_state=random_state
        )

        self.batch_size = int(batch_size)

    def _get_candidates(self, X, y):

        return generate_candidates_vectorized(
            self,
            X,
            y,
            batch_size=self.batch_size
        )

# ---- 노트북 셀 20: ScreenedLookaheadCART
class ScreenedLookaheadCART(VectorizedLookaheadCART):

    def __init__(
        self,
        screening_ratio=0.25,
        screening_mode="ratio",
        **kwargs
    ):

        super().__init__(**kwargs)

        if screening_mode not in ["ratio", "sqrt"]:
            raise ValueError("Invalid screening mode")

        if not 0 < screening_ratio <= 1:
            raise ValueError("Invalid screening ratio")

        self.screening_ratio = float(screening_ratio)
        self.screening_mode = screening_mode

    # --------------------------------------------------------
    # A. Initialize screening state
    # --------------------------------------------------------

    def fit(self, X, y):

        self.n_features_full_ = X.shape[1]

        self._screening_features = None
        self._active_features = None

        self.screening_decisions_ = 0
        self.screened_rollout_calls_ = 0

        self.screened_candidate_calls_ = 0
        self.screened_feature_sum_ = 0

        self.screening_logs_ = []

        return super().fit(X, y)

    # --------------------------------------------------------
    # B. Determine feature budget
    # --------------------------------------------------------

    def _feature_budget(self):

        p = self.n_features_full_

        if self.screening_mode == "sqrt":

            q = math.ceil(math.sqrt(p))

        else:

            q = math.ceil(
                self.screening_ratio * p
            )

        return min(p, max(1, q))

    # --------------------------------------------------------
    # C. Select top features using parent Gini gains
    # --------------------------------------------------------

    def _select_screening_features(
        self, candidates
    ):

        q = self._feature_budget()

        if q >= self.n_features_full_:

            return tuple(
                range(self.n_features_full_)
            )

        feature_scores = []

        for feature, candidate in candidates.items():

            best_gain = float(
                np.max(candidate["gains"])
            )

            feature_scores.append((
                best_gain,
                int(feature)
            ))

        # Deterministic ranking:
        # higher gain, then smaller feature index.

        feature_scores.sort(
            key=lambda item: (
                -item[0], item[1]
            )
        )

        selected = [

            feature

            for _, feature
            in feature_scores[:q]
        ]

        # If some features have no valid parent split,
        # complete the budget deterministically.

        if len(selected) < q:

            selected_set = set(selected)

            for feature in range(
                self.n_features_full_
            ):

                if feature not in selected_set:

                    selected.append(feature)
                    selected_set.add(feature)

                if len(selected) == q:
                    break

        # Original feature order is preserved.

        selected = tuple(sorted(selected))

        assert len(selected) == q
        assert len(set(selected)) == q

        return selected

    # --------------------------------------------------------
    # D. Preserve full upper-node candidate ranking
    # --------------------------------------------------------

    def _rank_candidates(
        self,
        y,
        candidates,
        criterion,
        k
    ):

        ranked = super()._rank_candidates(
            y,
            candidates,
            criterion,
            k
        )

        # k >= 2 identifies upper look-ahead ranking
        # in the current implementation.

        if k >= 2 and candidates:

            assert self._active_features is None

            selected = (
                self._select_screening_features(
                    candidates
                )
            )

            self._screening_features = selected

            self.screening_decisions_ += 1

            self.screening_logs_.append({

                "n_samples": len(y),

                "n_features":
                    self.n_features_full_,

                "selected_features":
                    len(selected),

                "feature_indices":
                    selected,

                "screening_ratio_actual":
                    len(selected)
                    / self.n_features_full_
            })

        return ranked

    # --------------------------------------------------------
    # E. Restrict only upper candidate evaluation
    # --------------------------------------------------------

    def _evaluate_candidate(
        self,
        X,
        y,
        depth,
        candidate
    ):

        is_upper_lookahead = (

            depth < self.lookahead_depth

            and depth + 1 < self.max_depth
        )

        previous_features = (
            self._active_features
        )

        if (
            is_upper_lookahead

            and self._screening_features
            is not None
        ):

            self._active_features = (
                self._screening_features
            )

            if (
                len(self._active_features)
                < self.n_features_full_
            ):

                self.screened_rollout_calls_ += 1

        else:

            # Ordinary regularized greedy evaluation
            # remains unrestricted.

            self._active_features = None

        try:

            return super()._evaluate_candidate(
                X, y, depth, candidate
            )

        finally:

            self._active_features = (
                previous_features
            )

    # --------------------------------------------------------
    # F. Restricted candidate generation
    # --------------------------------------------------------

    def _get_candidates(self, X, y):

        features = self._active_features

        # Actual tree growth and full screening control.

        if (
            features is None

            or len(features)
            == self.n_features_full_
        ):

            return super()._get_candidates(
                X, y
            )

        assert X.shape[1] == (
            self.n_features_full_
        )

        self.screened_candidate_calls_ += 1

        self.screened_feature_sum_ += (
            len(features)
        )

        # Generate candidates only for selected columns.
        #
        # The inherited cache stores candidates using
        # the exact restricted matrix and labels.
        # Cached feature IDs are local column positions.

        X_screened = X[:, features]

        local_candidates = (
            super()._get_candidates(
                X_screened, y
            )
        )

        # Restore original global feature indices.
        # The cache itself retains local indices.

        global_candidates = {

            int(features[local_feature]):
                candidate

            for local_feature, candidate
            in local_candidates.items()
        }

        assert set(global_candidates).issubset(
            set(features)
        )

        return global_candidates

    # --------------------------------------------------------
    # G. Complexity diagnostics
    # --------------------------------------------------------

    def complexity(self):

        result = super().complexity()

        result.update({

            "screening_decisions":
                self.screening_decisions_,

            "screened_rollout_calls":
                self.screened_rollout_calls_,

            "screened_candidate_calls":
                self.screened_candidate_calls_,

            "mean_screened_features": (

                self.screened_feature_sum_

                / max(
                    self.screened_candidate_calls_,
                    1
                )
            ),

            "feature_budget":
                self._feature_budget()
        })

        assert self._active_features is None

        return result

# ---- 노트북 셀 22: FloorScreenedLookaheadCART
class FloorScreenedLookaheadCART(
    ScreenedLookaheadCART
):

    def __init__(
        self,
        min_screen_features=8,
        **kwargs
    ):

        super().__init__(**kwargs)

        self.min_screen_features = int(
            min_screen_features
        )

        if self.min_screen_features < 1:

            raise ValueError(
                "min_screen_features must be positive"
            )

    def _feature_budget(self):

        original_budget = (
            super()._feature_budget()
        )

        return min(

            self.n_features_full_,

            max(
                self.min_screen_features,
                original_budget
            )
        )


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
