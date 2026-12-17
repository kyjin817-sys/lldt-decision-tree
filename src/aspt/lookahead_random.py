"""H4 비교용 무작위 Look-ahead (Random Look-ahead).

LLDT(aspt.spt:ASPT_LLDT, p_max = 0)와 추가 탐색 예산을 같게 두고, 탐색할 대상을
이득 순위가 아니라 무작위로 고른다.

- 부모 후보: 1순위(탐욕적) 분할은 LLDT와 같이 항상 후보 0으로 둔다. 나머지 parent_k − 1개는
  LLDT가 이득 2·3순위 변수를 쓰는 대신, 유효 후보가 있는 나머지 변수 중에서 무작위로 고른다.
- 가상 자식 변수: LLDT는 부모 노드의 이득 순위 상위 q개를 쓰고, 여기서는 유효 변수 중 q개를
  무작위로 고른다(q 계산식은 LLDT와 같음).
- 점수식, 동점 처리(후보 0 우선), 적용 조건, 실제 자식 노드의 전체 탐색은 LLDT와 같다.

따라서 노드마다 평가하는 부모 후보 수와 자식 변수 수가 LLDT와 같고, 차이는 "무엇을 볼지"를
이득 순위로 정하는지 무작위로 정하는지뿐이다.
"""

import numpy as np

from aspt.spt import ASPT_LLDT


class RandomLookahead(ASPT_LLDT):

    def _limited_lookahead(self, X, y, depth, feature_results):

        n_feat = len(feature_results)

        # 가상 자식 변수: LLDT와 같은 개수(q, 유효 변수 수를 넘지 않음)를 무작위로
        q = min(self._get_child_feature_count(X.shape[1]), n_feat)
        valid_features = feature_results["feature"].to_numpy(dtype=int)
        child_features = np.sort(
            self.rng_.choice(valid_features, size=q, replace=False)
        )

        # 부모 후보: 1순위는 고정, 나머지는 2순위 이하에서 무작위로
        k = min(self.parent_k, n_feat)
        if k > 1:
            others = np.sort(
                self.rng_.choice(np.arange(1, n_feat), size=k - 1, replace=False)
            )
            rows = np.concatenate([[0], others])
        else:
            rows = np.array([0])
        parent_candidates = feature_results.iloc[rows].reset_index(drop=True)

        scores = []
        for _, candidate in parent_candidates.iterrows():
            feature = int(candidate["feature"])
            threshold = float(candidate["threshold"])
            gain = float(candidate["gini_gain"])

            left = X[:, feature] < threshold
            masks = [left, ~left]
            weights = np.array([left.sum() / len(y), (~left).sum() / len(y)])
            child_gains = np.array([
                self._lldt_child_gain(X[mask], y[mask], depth + 1, child_features)
                for mask in masks
            ])
            scores.append(float(gain + np.dot(weights, child_gains)))

        scores = np.asarray(scores)
        # LLDT와 같은 동점 처리: 최고 점수와 gain_tol 이내이면 앞쪽(후보 0 = 탐욕적) 우선
        best_idx = int(np.flatnonzero(scores >= scores.max() - self.gain_tol)[0])
        chosen = parent_candidates.iloc[best_idx]

        return {
            "feature": int(chosen["feature"]),
            "threshold": float(chosen["threshold"]),
            "gain": float(chosen["gini_gain"]),
            "greedy_two_step_gain": float(scores[0]),
            "selected_two_step_gain": float(scores[best_idx]),
            "lookahead_improvement": max(float(scores[best_idx] - scores[0]), 0.0),
            "selected_candidate_rank": int(rows[best_idx]) + 1,
            "child_feature_count": len(child_features),
            "evaluated_candidates": len(scores),
            "split_changed": best_idx != 0,
        }
