"""Метод ближайших соседей, логистическая и линейная регрессии для плотных матриц."""

from inspect import signature

import numpy as np
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from scipy.special import logsumexp


def _features(X):
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2 or min(X.shape) == 0:
        raise ValueError("X должна быть непустой матрицей объекты × признаки")
    if not np.isfinite(X).all():
        raise ValueError("X содержит NaN или бесконечность")
    return X


def _target(y, n_samples, *, numeric=False):
    y = np.asarray(y, dtype=np.float64 if numeric else None)
    if y.shape != (n_samples,):
        raise ValueError("Для каждой строки X требуется ровно одна метка y")
    if numeric and not np.isfinite(y).all():
        raise ValueError("y содержит NaN или бесконечность")
    return y


class _Estimator:
    def get_params(self, deep=True):
        return {name: getattr(self, name) for name in signature(type(self)).parameters}

    def set_params(self, **params):
        unknown = set(params) - self.get_params().keys()
        if unknown:
            raise ValueError(f"Неизвестные параметры: {sorted(unknown)}")
        for name, value in params.items():
            setattr(self, name, value)
        return self

    def _prediction_features(self, X):
        if not hasattr(self, "n_features_in_"):
            raise RuntimeError("Сначала вызовите fit")
        X = _features(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError("Число признаков отличается от обучающей выборки")
        return X


class _Neighbors(_Estimator):
    def __init__(self, n_neighbors=5, weights="uniform"):
        self.n_neighbors = n_neighbors
        self.weights = weights

    def fit(self, X, y):
        X = _features(X)
        if (not isinstance(self.n_neighbors, (int, np.integer))
                or not 1 <= self.n_neighbors <= len(X)):
            raise ValueError("n_neighbors должно быть целым числом от 1 до размера выборки")
        if self.weights not in ("uniform", "distance"):
            raise ValueError("Поддерживаются веса uniform и distance")
        y = _target(y, len(X), numeric=self._estimator_type == "regressor")
        if self._estimator_type == "classifier":
            self.classes_, self._y = np.unique(y, return_inverse=True)
        else:
            self._y = y
        self._X = X
        self.n_features_in_ = X.shape[1]
        return self

    def _neighborhoods(self, X):
        """Обрабатываем запросы порциями, чтобы не хранить все попарные расстояния."""
        for start in range(0, len(X), 128):
            batch = X[start:start + 128]
            distances = cdist(batch, self._X, metric="sqeuclidean")
            # При равенстве расстояний предпочитаем более раннюю обучающую строку.
            indices = np.argsort(distances, axis=1, kind="stable")[:, :self.n_neighbors]
            if self.weights == "uniform":
                weights = np.ones(indices.shape)
            else:
                nearest = np.sqrt(np.take_along_axis(distances, indices, axis=1))
                exact = nearest == 0
                weights = np.divide(1.0, nearest, out=np.zeros_like(nearest), where=~exact)
                # Для совпадающего запроса голосуют только соседи с нулевым расстоянием.
                has_exact = exact.any(axis=1)
                weights[has_exact] = exact[has_exact]
            yield start, self._y[indices], weights


class KNNClassifier(_Neighbors):
    """Класс определяется взвешенным голосованием k ближайших соседей."""

    _estimator_type = "classifier"

    def predict_proba(self, X):
        X = self._prediction_features(X)
        probabilities = np.empty((len(X), len(self.classes_)))
        for start, labels, weights in self._neighborhoods(X):
            rows = np.arange(len(labels))[:, None]
            votes = np.zeros((len(labels), len(self.classes_)))
            np.add.at(votes, (rows, labels), weights)
            probabilities[start:start + len(labels)] = votes / votes.sum(axis=1, keepdims=True)
        return probabilities

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class KNNRegressor(_Neighbors):
    """Прогноз равен взвешенному среднему целевых значений k соседей."""

    _estimator_type = "regressor"

    def predict(self, X):
        X = self._prediction_features(X)
        predictions = np.empty(len(X))
        for start, values, weights in self._neighborhoods(X):
            predictions[start:start + len(values)] = np.average(values, axis=1, weights=weights)
        return predictions


class SoftmaxClassifier(_Estimator):
    """Логистическая регрессия с L2-штрафом. Свободный член не штрафуется."""

    _estimator_type = "classifier"

    def __init__(self, C=1.0, max_iter=150):
        self.C = C
        self.max_iter = max_iter

    def fit(self, X, y):
        X = _features(X)
        y = _target(y, len(X))
        classes, labels = np.unique(y, return_inverse=True)
        if len(classes) < 2:
            raise ValueError("Для классификации нужны хотя бы два класса")
        if not np.isfinite(self.C) or self.C <= 0:
            raise ValueError("C должно быть положительным конечным числом")
        if not isinstance(self.max_iter, (int, np.integer)) or self.max_iter < 1:
            raise ValueError("max_iter должно быть положительным целым числом")
        n_samples, n_features = X.shape
        n_classes = len(classes)
        rows = np.arange(n_samples)
        # В бинарном softmax логит равен разности весов двух классов.
        # Множитель 2 задаёт стандартный бинарный штраф ||w1 - w0||² / (2C).
        penalty = (2.0 if n_classes == 2 else 1.0) / self.C

        def loss_and_gradient(flat):
            parameters = flat.reshape(n_features + 1, n_classes)
            weights, bias = parameters[:-1], parameters[-1]
            scores = X @ weights + bias
            log_normalizer = logsumexp(scores, axis=1)
            loss = np.sum(log_normalizer - scores[rows, labels])
            loss += 0.5 * penalty * np.sum(weights ** 2)

            residuals = np.exp(scores - log_normalizer[:, None])
            residuals[rows, labels] -= 1
            gradient = np.empty_like(parameters)
            gradient[:-1] = X.T @ residuals + penalty * weights
            gradient[-1] = residuals.sum(axis=0)
            return loss / n_samples, gradient.ravel() / n_samples

        initial = np.zeros((n_features + 1) * n_classes)
        result = minimize(
            loss_and_gradient, initial, jac=True, method="L-BFGS-B",
            options={"maxiter": self.max_iter, "ftol": 1e-12, "gtol": 1e-7},
        )
        parameters = result.x.reshape(n_features + 1, n_classes)
        self.coef_ = parameters[:-1].T
        self.intercept_ = parameters[-1]
        self.classes_ = classes
        self.n_features_in_ = n_features
        self.n_iter_ = result.nit
        self.converged_ = bool(result.success)
        return self

    def predict_proba(self, X):
        X = self._prediction_features(X)
        scores = X @ self.coef_.T + self.intercept_
        return np.exp(scores - logsumexp(scores, axis=1, keepdims=True))

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class LinearRegressor(_Estimator):
    """Минимизирует сумму квадратов ошибок плюс alpha * ||w||²."""

    _estimator_type = "regressor"

    def __init__(self, fit_intercept=True, alpha=0.0):
        self.fit_intercept = fit_intercept
        self.alpha = alpha

    def fit(self, X, y):
        X = _features(X)
        y = _target(y, len(X), numeric=True)
        if not np.isfinite(self.alpha) or self.alpha < 0:
            raise ValueError("alpha должно быть конечным неотрицательным числом")
        if self.fit_intercept:
            x_mean, y_mean = X.mean(axis=0), y.mean()
            X, y = X - x_mean, y - y_mean
        if self.alpha == 0:
            self.coef_ = np.linalg.lstsq(X, y, rcond=None)[0]
        else:
            # SVD даёт решение Ridge даже при линейно зависимых признаках.
            U, singular, Vt = np.linalg.svd(X, full_matrices=False)
            factors = singular / (singular ** 2 + self.alpha)
            self.coef_ = Vt.T @ (factors * (U.T @ y))
        self.intercept_ = y_mean - x_mean @ self.coef_ if self.fit_intercept else 0.0
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X):
        X = self._prediction_features(X)
        return X @ self.coef_ + self.intercept_
