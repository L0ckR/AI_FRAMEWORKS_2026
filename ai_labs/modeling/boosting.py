"""Градиентный бустинг для квадратичной ошибки и многоклассовой кросс-энтропии."""

import numpy as np

from .trees import CARTRegressor, _Node, _matrix, _positive_integer


def _softmax(scores):
    shifted = scores - scores.max(axis=1, keepdims=True)
    weights = np.exp(shifted)
    return weights / weights.sum(axis=1, keepdims=True)


class _SoftmaxTree(CARTRegressor):
    """Общая структура разбиений для всех компонент вектора антиградиента."""

    def fit_gradients(self, binned, cutpoints, gradients):
        self.n_features_in_ = binned.shape[1]
        self.n_classes_ = gradients.shape[1]
        rng = np.random.default_rng(self.random_state)
        feature_order = rng.permutation(self.n_features_in_)
        fitted = np.empty_like(gradients)

        def grow(rows, depth):
            residuals = gradients[rows]
            totals = residuals.sum(axis=0, dtype=np.float64)
            best_feature = -1
            gain = 0.0
            if depth < self.max_depth and len(rows) >= 2 * self.min_samples_leaf:
                # Для всех разбиений оцениваем уменьшение суммы квадратов
                # векторов остатков. Сортируем только целые номера бинов.
                for feature in feature_order:
                    if not len(cutpoints[feature]):
                        continue
                    bins = binned[rows, feature]
                    counts = np.bincount(bins, minlength=len(cutpoints[feature]) + 1)
                    used = np.flatnonzero(counts)
                    left_n = np.cumsum(counts[used])[:-1]
                    right_n = len(rows) - left_n
                    valid = (left_n >= self.min_samples_leaf) & (right_n >= self.min_samples_leaf)
                    if not valid.any():
                        continue
                    order = np.argsort(bins, kind="stable")
                    group_starts = np.r_[0, left_n]
                    sums = np.add.reduceat(residuals[order], group_starts, axis=0, dtype=np.float64)
                    left_sum = np.cumsum(sums, axis=0)[:-1][valid]
                    nl, nr = left_n[valid], right_n[valid]
                    # gain = nl * nr / n * ||mean_left - mean_right||²
                    difference = left_sum / nl[:, None] - (totals - left_sum) / nr[:, None]
                    gains = nl * nr / len(rows) * np.einsum("ij,ij->i", difference, difference)
                    pos = np.argmax(gains)
                    if gains[pos] > gain:
                        gain = gains[pos]
                        best_feature = feature
                        best_bin = used[:-1][valid][pos]

            if best_feature != -1:
                mask = binned[rows, best_feature] <= best_bin
                node = _Node(None)
                node.feature = best_feature
                node.threshold = cutpoints[best_feature][best_bin]
                node.left = grow(rows[mask], depth + 1)
                node.right = grow(rows[~mask], depth + 1)
                return node

            # После выбора области оцениваем шаг Ньютона отдельно для каждого
            # класса. При r = y - p выполнено |r|(1-|r|) = p(1-p).
            absolute = np.abs(residuals)
            curvature = (absolute * (1.0 - absolute)).sum(axis=0, dtype=np.float64)
            k = self.n_classes_
            value = (k - 1) / k * totals / np.maximum(curvature, 1e-12)
            # Ограничиваем изменение логита при почти нулевой кривизне.
            value = np.clip(value, -5.0, 5.0)
            fitted[rows] = value
            return _Node(value)

        self.root_ = grow(np.arange(len(gradients)), 0)
        return fitted

    def predict(self, X):
        return self._values(X, (self.n_classes_,))


class _GradientBoosting:
    def __init__(self, n_estimators=24, learning_rate=0.1, max_depth=3,
                 min_samples_leaf=5, random_state=42, max_bins=12):
        self.n_estimators = _positive_integer(n_estimators, "n_estimators")
        self.learning_rate = float(learning_rate)
        if not np.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive and finite")
        if not isinstance(max_depth, (int, np.integer)) or max_depth < 0:
            raise ValueError("max_depth must be a non-negative integer")
        self.max_depth = max_depth
        self.min_samples_leaf = _positive_integer(min_samples_leaf, "min_samples_leaf")
        self.max_bins = _positive_integer(max_bins, "max_bins")
        if self.max_bins < 2:
            raise ValueError("max_bins must be at least 2")
        self.random_state = random_state

    def _training_data(self, X, y):
        X = _matrix(X)
        y = np.asarray(y)
        if y.ndim != 1 or len(y) != len(X) or not len(y):
            raise ValueError("X and y must contain the same positive number of rows")
        self.n_features_in_ = X.shape[1]
        return X, y

    def _new_tree(self, tree_type, rng):
        return tree_type(max_depth=self.max_depth, min_samples_leaf=self.min_samples_leaf,
                         random_state=int(rng.integers(2**31 - 1)), max_bins=self.max_bins)

    def _predict_scores(self, X):
        if not hasattr(self, "estimators_"):
            raise ValueError("fit the model before predicting")
        X = _matrix(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError("X has a different number of features than the training data")
        scores = np.broadcast_to(self.initial_, (len(X),) + self.initial_.shape).copy()
        for tree in self.estimators_:
            scores += self.learning_rate * tree.predict(X)
        return scores


class GradientBoostingRegressor(_GradientBoosting):
    """Последовательное обучение CART на остатках прогноза при MSE."""

    def fit(self, X, y):
        X, y = self._training_data(X, y)
        y = np.asarray(y, dtype=np.float64)
        if not np.isfinite(y).all():
            raise ValueError("regression requires finite targets")
        self.initial_ = y.mean()
        prediction = np.full(len(y), self.initial_)
        self.estimators_ = []
        binned, cuts = CARTRegressor.prepare_features(X, self.max_bins)
        rng = np.random.default_rng(self.random_state)
        for _ in range(self.n_estimators):
            tree = self._new_tree(CARTRegressor, rng)
            tree.fit_binned(binned, cuts, y - prediction)
            prediction += self.learning_rate * tree.predict(X)
            self.estimators_.append(tree)
        return self

    def predict(self, X):
        return self._predict_scores(X)


class GradientBoostingClassifier(_GradientBoosting):
    """Бустинг многоклассового softmax с одним векторным деревом на шаг."""

    def fit(self, X, y):
        X, y = self._training_data(X, y)
        self.classes_, labels = np.unique(y, return_inverse=True)
        self.initial_ = np.log(np.bincount(labels) / len(y))
        scores = np.broadcast_to(self.initial_, (len(y), len(self.classes_))).copy()
        self.estimators_ = []
        binned, cuts = CARTRegressor.prepare_features(X, self.max_bins)
        rng = np.random.default_rng(self.random_state)
        rows = np.arange(len(y))
        for _ in range(self.n_estimators):
            gradients = -_softmax(scores)
            gradients[rows, labels] += 1.0
            tree = self._new_tree(_SoftmaxTree, rng)
            update = tree.fit_gradients(binned, cuts, gradients)
            scores += self.learning_rate * update
            self.estimators_.append(tree)
        return self

    def predict_proba(self, X):
        return _softmax(self._predict_scores(X))

    def predict(self, X):
        return self.classes_[np.argmax(self._predict_scores(X), axis=1)]
