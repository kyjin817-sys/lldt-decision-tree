"""LicketySPLIT(SPLIT 계열 최신 Look-ahead 트리) 비교 모델 래퍼.

Babbar et al., "Near-Optimal Decision Trees in a SPLIT Second", ICML 2025 의 LicketySPLIT 을
저자 측 패키지(pip install licketysplit)로 돌린다. 연속 변수는 패키지가 권장하는
ThresholdGuessBinarizer(그래디언트 부스팅 임계값 추정)로 이진화하며, 이진화는 fit 에 들어온
학습 데이터만으로 한다(시험·검증 데이터 미사용).

    LicketySPLITTree(max_depth, lambda_leaf)
        max_depth  : 깊이 상한(depth_budget). 다른 모델과 같은 {3, 5, 8} 에서 고름
        lambda_leaf: 잎 수 벌점(목적식 = 학습 오분류 + lambda·n·잎 수)

이진화의 변수 제거(column_elimination)는 끈다. 켜면 부스팅을 반복 학습해 한 번 학습에 수십 초가 걸리고
(banknote 50초 대 0.15초), 끄면 부스팅이 찾은 임계값을 모두 이진 변수로 쓴다.

결측값은 러너의 전처리(중앙값 대체)를 거친 뒤 들어오므로 여기서는 다루지 않는다.
"""

import numpy as np


class LicketySPLITTree:

    def __init__(self, max_depth=5, lambda_leaf=0.01, lookahead_k=1,
                 gbdt_estimators=100, gbdt_depth=3, gbdt_lr=0.1,
                 column_elimination=False, random_state=None):
        self.max_depth = max_depth
        self.lambda_leaf = lambda_leaf
        self.lookahead_k = lookahead_k
        self.gbdt_estimators = gbdt_estimators
        self.gbdt_depth = gbdt_depth
        self.gbdt_lr = gbdt_lr
        self.column_elimination = column_elimination
        self.random_state = random_state

    def fit(self, X, y):
        from licketysplit import LicketySPLITClassifier, ThresholdGuessBinarizer

        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)
        # 학습 fold 에 없는 클래스가 있어도 0..K'-1 로 다시 매긴 뒤 classes_ 로 되돌린다
        self.classes_, y_enc = np.unique(y, return_inverse=True)
        self.single_class_ = len(self.classes_) == 1
        self.binarizer_ = None
        self.model_ = None
        if self.single_class_:
            self.n_bin_features_ = 0
            return self
        rs = 0 if self.random_state is None else int(self.random_state) % (2**31 - 1)
        self.binarizer_ = ThresholdGuessBinarizer(
            learning_rate=self.gbdt_lr, n_estimators=self.gbdt_estimators,
            max_depth=self.gbdt_depth, random_state=rs,
            column_elimination=self.column_elimination)
        B = np.asarray(self.binarizer_.fit_transform(X, y_enc))
        self.n_bin_features_ = B.shape[1]
        self.model_ = LicketySPLITClassifier(
            depth_budget=int(self.max_depth), lambda_leaf=float(self.lambda_leaf),
            lookahead_k=int(self.lookahead_k))
        self.model_.fit(B, y_enc)
        return self

    def _transform(self, X):
        return np.asarray(self.binarizer_.transform(np.asarray(X, dtype=np.float64)))

    def predict(self, X):
        if self.single_class_:
            return np.full(len(X), self.classes_[0])
        return self.classes_[np.asarray(self.model_.predict(self._transform(X))).astype(int)]

    def predict_proba(self, X):
        if self.single_class_:
            return np.ones((len(X), 1))
        P = np.asarray(self.model_.predict_proba(self._transform(X)), dtype=np.float64)
        if P.shape[1] != len(self.classes_):  # 확률 열이 부족하면 예측 클래스에 1을 준다
            Q = np.zeros((len(X), len(self.classes_)))
            Q[np.arange(len(X)), np.asarray(self.model_.predict(self._transform(X))).astype(int)] = 1.0
            return Q
        return P

    def complexity(self):
        if self.single_class_:
            return {"depth": 0, "n_leaves": 1, "n_bin_features": 0}
        leaves = self.model_.leaf_counts()
        n_leaves = int(leaves["total"]) if isinstance(leaves, dict) else int(leaves)
        depth = None
        try:
            paths = self.model_.get_tree_paths()[0]  # (잎마다 분할 변수 경로, 잎 예측) 중 경로
            depth = max((len(p) for p in paths), default=0)
        except Exception:
            pass
        out = {"n_leaves": n_leaves, "n_bin_features": int(self.n_bin_features_)}
        if depth is not None:
            out["depth"] = int(depth)
        return out
