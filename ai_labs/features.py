"""Все преобразования обучаются на train соответствующего фолда."""
from hashlib import sha256
from pathlib import Path

import numpy as np
import sklearn
from joblib import Memory
from scipy.sparse import hstack
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler, normalize

from . import dataset
from .dataset import ROOT, SEED, load_splits

memory = Memory(ROOT / "data" / "interim" / "features", verbose=0)
# Инвалидация кеша при изменении признаков, выборок или версии sklearn.
VERSION = sha256(Path(__file__).read_bytes() + Path(dataset.__file__).read_bytes()
                 + sklearn.__version__.encode()).hexdigest()


def bank_features(train, evaluation, extended):
    word = TfidfVectorizer(ngram_range=(1, 2 if extended else 1), min_df=2,
                           max_features=12000, sublinear_tf=extended)
    a = word.fit_transform(train.text)
    b = word.transform(evaluation.text)
    if extended:
        chars = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), min_df=3,
                                max_features=14000, sublinear_tf=True)
        a = hstack([a, chars.fit_transform(train.text)]).tocsr()
        b = hstack([b, chars.transform(evaluation.text)]).tocsr()
    svd = TruncatedSVD(n_components=64 if extended else 40, n_iter=5, random_state=SEED)
    return normalize(svd.fit_transform(a)), normalize(svd.transform(b))


def anime_features(train, evaluation, extended):
    def numeric(frame):
        if not extended:
            return frame[["episodes", "year"]].to_numpy(dtype=float)
        season = 2 * np.pi * (frame.month - 1) / 12
        return np.column_stack([np.log1p(frame.episodes), frame.year,
                                np.sin(season), np.cos(season)])
    imputer = SimpleImputer(strategy="median", add_indicator=True)
    a = imputer.fit_transform(numeric(train))
    b = imputer.transform(numeric(evaluation))
    if extended:
        chars = TfidfVectorizer(analyzer="char", ngram_range=(1, 2), min_df=3,
                                max_features=15000, sublinear_tf=True)
        svd = TruncatedSVD(n_components=24, random_state=SEED)
        descriptions = svd.fit_transform(chars.fit_transform(train.summary))
        a = np.column_stack([a, descriptions])
        b = np.column_stack([b, svd.transform(chars.transform(evaluation.summary))])
    scaler = StandardScaler()
    return scaler.fit_transform(a), scaler.transform(b)


@memory.cache
def _matrices(task, extended, fold, version):
    train, test = load_splits()[task]
    if fold is None:
        fit, evaluate = train, test
    else:
        splitter = (StratifiedKFold if task == "classification" else KFold)(
            n_splits=3, shuffle=True, random_state=SEED)
        a, b = list(splitter.split(train, train.y))[fold]
        fit, evaluate = train.iloc[a], train.iloc[b]
    transform = bank_features if task == "classification" else anime_features
    x, x_eval = transform(fit, evaluate, extended)
    return (np.ascontiguousarray(x), fit.y.to_numpy(),
            np.ascontiguousarray(x_eval), evaluate.y.to_numpy())


def matrices(task, extended=False, fold=None):
    """fold=None возвращает полную обучающую и отложенную тестовую выборки."""
    return _matrices(task, extended, fold, VERSION)
