"""Гистограммные деревья CART и случайный лес, реализованные на NumPy."""

import numpy as np


def _matrix(X):
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2 or not X.shape[1] or not np.isfinite(X).all():
        raise ValueError("X must be a finite two-dimensional feature matrix")
    return X


def _positive_integer(value, name):
    if not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _feature_count(setting, n_features):
    if setting is None:
        return n_features
    if isinstance(setting, str) and setting == "sqrt":
        return max(1, int(np.sqrt(n_features)))
    if isinstance(setting, (int, np.integer)) and 1 <= setting <= n_features:
        return int(setting)
    if isinstance(setting, (float, np.floating)) and 0 < setting <= 1:
        return max(1, int(setting * n_features))
    raise ValueError("max_features must be None, 'sqrt', a feature count, or a fraction")


class _Node:
    def __init__(self, value):
        self.value = value
        self.feature = -1
        self.threshold = None
        self.left = None
        self.right = None


class _CART:
    def __init__(self, max_depth=5, min_samples_leaf=1, max_features=None,
                 random_state=42, max_bins=12):
        if max_depth is not None and (
            not isinstance(max_depth, (int, np.integer)) or max_depth < 0
        ):
            raise ValueError("max_depth must be a non-negative integer or None")
        self.max_depth = max_depth
        self.min_samples_leaf = _positive_integer(min_samples_leaf, "min_samples_leaf")
        self.max_features = max_features
        self.random_state = random_state
        self.max_bins = _positive_integer(max_bins, "max_bins")
        if self.max_bins < 2:
            raise ValueError("max_bins must be at least 2")

    @staticmethod
    def prepare_features(X, max_bins=12):
        """Находит пороги на обучающей выборке и возвращает (номера бинов, пороги)."""
        X = _matrix(X)
        if not len(X) or _positive_integer(max_bins, "max_bins") < 2:
            raise ValueError("binning requires training rows and at least two bins")
        dtype = np.min_scalar_type(max_bins - 1)
        binned = np.empty(X.shape, dtype=dtype, order="F")
        cutpoints = []
        ranks = (np.arange(1, max_bins) * len(X) + max_bins - 1) // max_bins
        for feature in range(X.shape[1]):
            column = X[:, feature]
            values, counts = np.unique(column, return_counts=True)
            if len(values) <= max_bins:
                # Для дискретных признаков проверяем все границы.
                positions = np.arange(len(values) - 1)
            else:
                # Если квантиль попал в повторяющиеся значения, берём границу один раз.
                positions = np.unique(np.searchsorted(np.cumsum(counts), ranks))
                positions = positions[positions < len(values) - 1]
            # Порог посередине зазора определяет класс и для новых значений признака.
            low, high = values[positions], values[positions + 1]
            cuts = low * 0.5 + high * 0.5
            cuts = np.where(cuts < high, cuts, low)
            binned[:, feature] = np.searchsorted(cuts, column, side="left")
            cutpoints.append(cuts)
        return binned, cutpoints

    def fit(self, X, y):
        binned, cutpoints = self.prepare_features(X, self.max_bins)
        return self.fit_binned(binned, cutpoints, y)

    def fit_binned(self, binned, cutpoints, y):
        """Обучает дерево на ранее подготовленных бинах с общей сеткой порогов."""
        binned = np.asarray(binned)
        y = np.asarray(y)
        if (binned.ndim != 2 or binned.shape[1] != len(cutpoints)
                or not binned.shape[1] or not len(binned)
                or y.ndim != 1 or len(y) != len(binned)):
            raise ValueError("incompatible feature matrix, cutpoints, and target")
        self.n_features_in_ = binned.shape[1]
        n_candidates = _feature_count(self.max_features, self.n_features_in_)
        rng = np.random.default_rng(self.random_state)
        target = self._encode_target(y)

        def grow(rows, depth):
            labels = target[rows]
            value, pure = self._leaf_value(labels)
            node = _Node(value)
            if (pure or len(rows) < 2 * self.min_samples_leaf
                    or (self.max_depth is not None and depth >= self.max_depth)):
                return node

            if n_candidates == self.n_features_in_:
                features = range(self.n_features_in_)
            else:
                features = rng.permutation(self.n_features_in_)
            best_score = -np.inf
            best_feature = -1
            best_bin = -1
            for attempt, feature in enumerate(features):
                # При выборе константных признаков продолжаем поиск допустимого разбиения.
                if attempt >= n_candidates and best_feature != -1:
                    break
                n_bins = len(cutpoints[feature]) + 1
                if n_bins == 1:
                    continue
                bins = binned[rows, feature].astype(np.intp, copy=False)
                left_n = np.cumsum(np.bincount(bins, minlength=n_bins))[:-1]
                right_n = len(rows) - left_n
                valid = np.flatnonzero(
                    (left_n >= self.min_samples_leaf) & (right_n >= self.min_samples_leaf)
                )
                if not len(valid):
                    continue
                scores = self._scores(bins, labels, n_bins, valid, left_n[valid],
                                      right_n[valid], value)
                position = int(np.argmax(scores))
                if scores[position] > best_score:
                    best_score = scores[position]
                    best_feature = feature
                    best_bin = valid[position]
            if best_feature != -1:
                goes_left = binned[rows, best_feature] <= best_bin
                node.feature = best_feature
                node.threshold = cutpoints[best_feature][best_bin]
                node.left = grow(rows[goes_left], depth + 1)
                node.right = grow(rows[~goes_left], depth + 1)
            return node

        self.root_ = grow(np.arange(len(y)), 0)
        return self

    def _values(self, X, shape):
        if not hasattr(self, "root_"):
            raise ValueError("fit the tree before predicting")
        X = _matrix(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError("X has a different number of features than the training data")
        out = np.empty((len(X),) + shape, dtype=np.float64)
        pending = [(self.root_, np.arange(len(X)))]
        while pending:
            node, rows = pending.pop()
            if not len(rows):
                continue
            if node.feature == -1:
                out[rows] = node.value
                continue
            goes_left = X[rows, node.feature] <= node.threshold
            pending.append((node.left, rows[goes_left]))
            pending.append((node.right, rows[~goes_left]))
        return out


class CARTClassifier(_CART):
    """CART с критерием Джини и распределением классов в каждом листе."""

    def _encode_target(self, y):
        self.classes_, labels = np.unique(y, return_inverse=True)
        return labels

    def _leaf_value(self, labels):
        counts = np.bincount(labels, minlength=len(self.classes_))
        return counts / len(labels), counts.max() == len(labels)

    def _scores(self, bins, labels, n_bins, valid, left_n, right_n, value):
        n_classes = len(self.classes_)
        counts = np.bincount(bins * n_classes + labels, minlength=n_bins * n_classes)
        cumulative = np.cumsum(counts.reshape(n_bins, n_classes), axis=0)
        left = cumulative[valid]
        right = cumulative[-1] - left
        # Минимизация взвешенной нечистоты Джини равносильна максимизации этой суммы.
        return (np.sum(left * left, axis=1) / left_n
                + np.sum(right * right, axis=1) / right_n)

    def predict_proba(self, X):
        return self._values(X, (len(self.classes_),))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class CARTRegressor(_CART):
    """CART с квадратичной ошибкой и средним значением цели в листе."""

    def _encode_target(self, y):
        y = np.asarray(y, dtype=np.float64)
        if not np.isfinite(y).all():
            raise ValueError("regression requires finite targets")
        return y

    def _leaf_value(self, labels):
        return labels.mean(), labels.min() == labels.max()

    def _scores(self, bins, labels, n_bins, valid, left_n, right_n, value):
        # Центрирование защищает вычисления от большого общего сдвига в y.
        totals = np.bincount(bins, weights=labels - value, minlength=n_bins)
        cumulative = np.cumsum(totals)
        left_sum = cumulative[valid]
        right_sum = cumulative[-1] - left_sum
        return left_sum**2 / left_n + right_sum**2 / right_n

    def predict(self, X):
        return self._values(X, ())


class _RandomForest:
    def __init__(self, n_estimators=25, max_depth=7, min_samples_leaf=1,
                 max_features="sqrt", bootstrap=True, random_state=42, max_bins=12):
        self.n_estimators = _positive_integer(n_estimators, "n_estimators")
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.random_state = random_state
        self.max_bins = max_bins

    def fit(self, X, y):
        X = _matrix(X)
        y = np.asarray(y)
        if y.ndim != 1 or len(y) != len(X) or not len(y):
            raise ValueError("X and y must contain the same positive number of rows")
        self.n_features_in_ = X.shape[1]
        labels = self._encode_target(y)
        # Границы вычисляются один раз по обучающим X. Для каждого дерева независимо
        # выбираются строки бутстрэпа и наборы признаков в узлах.
        binned, cutpoints = _CART.prepare_features(X, self.max_bins)
        self.estimators_ = []
        rng = np.random.default_rng(self.random_state)
        for _ in range(self.n_estimators):
            seed = int(rng.integers(2**31 - 1))
            tree = self.tree_type(max_depth=self.max_depth, min_samples_leaf=self.min_samples_leaf,
                                  max_features=self.max_features, random_state=seed,
                                  max_bins=self.max_bins)
            if self.bootstrap:
                rows = rng.integers(len(X), size=len(X))
                tree.fit_binned(binned[rows], cutpoints, labels[rows])
            else:
                tree.fit_binned(binned, cutpoints, labels)
            self.estimators_.append(tree)
        return self


class RandomForestClassifier(_RandomForest):
    """Случайный лес, усредняющий вероятности классов отдельных деревьев."""

    tree_type = CARTClassifier

    def _encode_target(self, y):
        self.classes_, labels = np.unique(y, return_inverse=True)
        return labels

    def predict_proba(self, X):
        X = _matrix(X)
        probabilities = np.zeros((len(X), len(self.classes_)))
        for tree in self.estimators_:
            # В бутстрэп-выборке могут отсутствовать редкие классы.
            probabilities[:, tree.classes_] += tree.predict_proba(X)
        return probabilities / len(self.estimators_)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class RandomForestRegressor(_RandomForest):
    """Случайный лес, усредняющий численные прогнозы отдельных деревьев."""

    tree_type = CARTRegressor

    def _encode_target(self, y):
        return np.asarray(y, dtype=np.float64)

    def predict(self, X):
        X = _matrix(X)
        predictions = np.zeros(len(X))
        for tree in self.estimators_:
            predictions += tree.predict(X)
        return predictions / len(self.estimators_)
