"""Единый протокол выбора параметров и проверки на отложенных данных."""
import json
from itertools import product

import numpy as np
import pandas as pd
from sklearn import ensemble, linear_model, neighbors, tree
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, root_mean_squared_error
from threadpoolctl import threadpool_limits

from .dataset import SEED
from .features import matrices
from .modeling import boosting, neighbors_linear, trees

TASKS = ("classification", "regression")
NAMES = {1: "KNN", 2: "Linear", 3: "Tree", 4: "Forest", 5: "Boosting"}


def parameters(lab, task, tuned):
    if lab == 1:
        return {"n_neighbors": 9 if tuned else 5, "weights": "distance" if tuned else "uniform"}
    if lab == 2:
        if task == "classification":
            return {"C": 8.0 if tuned else 1.0, "max_iter": 250}
        return {"alpha": 40.0 if tuned else 0.0}
    if lab == 3:
        return {"max_depth": 12 if tuned else 6, "min_samples_leaf": 4 if tuned else 1}
    if lab == 4:
        return {"n_estimators": 36 if tuned else 18, "max_depth": 13 if tuned else 8,
                "min_samples_leaf": 2, "max_features": "sqrt" if task == "classification" else None}
    return {"n_estimators": 24 if tuned else 12, "max_depth": 3 if tuned else 2,
            "learning_rate": 0.15 if tuned else 0.1, "min_samples_leaf": 12, "max_bins": 16}


def estimator(lab, task, implementation, params):
    classifier = task == "classification"
    if implementation == "numpy":
        families = {
            1: (neighbors_linear.KNNClassifier, neighbors_linear.KNNRegressor),
            2: (neighbors_linear.SoftmaxClassifier, neighbors_linear.LinearRegressor),
            3: (trees.CARTClassifier, trees.CARTRegressor),
            4: (trees.RandomForestClassifier, trees.RandomForestRegressor),
            5: (boosting.GradientBoostingClassifier, boosting.GradientBoostingRegressor),
        }
        cls = families[lab][0 if classifier else 1]
        return cls(**params)
    if lab == 1:
        cls = neighbors.KNeighborsClassifier if classifier else neighbors.KNeighborsRegressor
        return cls(algorithm="brute", **params)
    if lab == 2:
        if classifier:
            return linear_model.LogisticRegression(**params)
        return linear_model.Ridge(**params) if params["alpha"] else linear_model.LinearRegression()
    if lab == 3:
        cls = tree.DecisionTreeClassifier if classifier else tree.DecisionTreeRegressor
    elif lab == 4:
        cls = ensemble.RandomForestClassifier if classifier else ensemble.RandomForestRegressor
    else:
        cls = ensemble.HistGradientBoostingClassifier if classifier else ensemble.HistGradientBoostingRegressor
        params = dict(params)
        params["max_iter"] = params.pop("n_estimators")
        params["early_stopping"] = False
    return cls(random_state=SEED, **params)


def metrics(task, truth, pred):
    if task == "classification":
        return {"macro_f1": f1_score(truth, pred, average="macro", zero_division=0),
                "accuracy": accuracy_score(truth, pred)}
    return {"mae": mean_absolute_error(truth, pred), "rmse": root_mean_squared_error(truth, pred)}


def validation(lab):
    """Факторный план 2×2. Первичная метрика определяет выбор независимо для двух задач."""
    rows = []
    with threadpool_limits(limits=1):
        for task in TASKS:
            primary = "macro_f1" if task == "classification" else "mae"
            for extended, tuned in product((False, True), repeat=2):
                params = parameters(lab, task, tuned)
                values = []
                for fold in range(3):
                    x, y, x_val, y_val = matrices(task, extended, fold)
                    model = estimator(lab, task, "sklearn", params).fit(x, y)
                    values.append(metrics(task, y_val, model.predict(x_val))[primary])
                rows.append(dict(task=task, features="extended" if extended else "basic",
                                 tuned=tuned, params=json.dumps(params), metric=primary,
                                 fold_1=values[0], fold_2=values[1], fold_3=values[2],
                                 mean=np.mean(values), sd=np.std(values, ddof=1)))
    return pd.DataFrame(rows)


def winners(cv):
    selected = {}
    for task, group in cv.groupby("task"):
        idx = group["mean"].idxmax() if task == "classification" else group["mean"].idxmin()
        row = group.loc[idx]
        selected[task] = (row.features == "extended", bool(row.tuned))
    return selected


def test_results(lab, implementation, stage, choices):
    rows = []
    with threadpool_limits(limits=1):
        for task in TASKS:
            extended, tuned = choices[task]
            params = parameters(lab, task, tuned)
            x, y, x_test, y_test = matrices(task, extended)
            pred = estimator(lab, task, implementation, params).fit(x, y).predict(x_test)
            rows.append(dict(lab=lab, algorithm=NAMES[lab], task=task,
                             implementation=implementation, stage=stage,
                             features="extended" if extended else "basic",
                             params=json.dumps(params), **metrics(task, y_test, pred)))
    return pd.DataFrame(rows)
