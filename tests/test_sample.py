import sys
from pathlib import Path

import numpy as np

sys.path.append(str(Path(__file__).resolve().parents[1]))

from GridSearchEpoch import GridSearchEpochCV


class DummyEstimator:
    def __init__(self, bias=0):
        self.bias = bias

    def set_params(self, **params):
        for key, value in params.items():
            setattr(self, key, value)
        return self

    def fit(self, X, y, X_test, y_test):
        self.n_samples_ = len(X)
        self.n_val_samples_ = len(X_test)
        return self

    def get_val_scores(self):
        base = float(self.bias)
        return [base, base + 1.0, base + 0.5]


class ScalarEstimator(DummyEstimator):
    def get_val_scores(self):
        return [float(self.bias)]


def test_best_params_include_epoch():
    X = np.array([[0], [1], [2], [3], [4], [5]])
    y = np.array([0, 0, 1, 1, 1, 0])
    splits = [
        (np.array([2, 3, 4, 5]), np.array([0, 1])),
        (np.array([0, 1, 4, 5]), np.array([2, 3])),
        (np.array([0, 1, 2, 3]), np.array([4, 5])),
    ]
    search = GridSearchEpochCV(DummyEstimator(), {"bias": [0.1, 0.8]})
    search.fit(X, y, splits)
    assert search.best_params_ == {"bias": 0.8, "epoch": 1}


def test_scalar_scores_work_like_single_epoch():
    X = np.array([[0], [1], [2], [3]])
    y = np.array([0, 1, 0, 1])
    splits = [
        (np.array([2, 3]), np.array([0, 1])),
        (np.array([0, 1]), np.array([2, 3])),
    ]
    search = GridSearchEpochCV(ScalarEstimator(), {"bias": [0.2, 0.9]})
    search.fit(X, y, splits)
    assert search.best_params_ == {"bias": 0.9, "epoch": 0}
    assert search.best_score_ == 0.9
