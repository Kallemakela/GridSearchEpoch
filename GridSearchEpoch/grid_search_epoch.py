"""Simple GridSearchCV-like tuner with implicit epoch search."""

from __future__ import annotations

from copy import deepcopy
from itertools import product


def _param_sets(param_grid: dict[str, list]) -> list[dict]:
    keys = list(param_grid)
    return [
        dict(zip(keys, values)) for values in product(*(param_grid[k] for k in keys))
    ]


def pick_params(
    params_with_epoch: list[dict], mean_scores: list[float], maximize: bool
):
    pick = max if maximize else min
    best_score = pick(mean_scores)
    best_index = mean_scores.index(best_score)
    best_params = params_with_epoch[best_index]
    return best_score, best_index, best_params


class GridSearchEpochCV:
    """Grid search that also selects epoch.

    Estimator must implement `fit(X, y, X_val, y_val)` and `get_val_scores()`.
    """

    def __init__(
        self,
        estimator,
        param_grid: dict[str, list],
        refit: bool = True,
        maximize: bool = True,
    ):
        self.estimator = estimator
        self.param_grid = param_grid
        self.refit = refit
        self.maximize = maximize

    def fit(self, X, y, splits):
        splits = list(splits)
        param_sets = _param_sets(self.param_grid)
        params_with_epoch = []
        mean_scores = []
        for params in param_sets:
            split_scores = []
            for train_idx, test_idx in splits:
                model = deepcopy(self.estimator)
                if hasattr(model, "set_params"):
                    model.set_params(**params)
                else:
                    for key, value in params.items():
                        setattr(model, key, value)
                X_train = X[train_idx]
                y_train = y[train_idx]
                X_test = X[test_idx]
                y_test = y[test_idx]
                model.fit(X_train, y_train, X_test, y_test)
                split_scores.append(model.get_val_scores())
            n_splits = len(split_scores)
            n_epochs = len(split_scores[0])
            epoch_scores = [
                sum(s[e] for s in split_scores) / n_splits for e in range(n_epochs)
            ]
            for epoch, score in enumerate(epoch_scores):
                full_params = dict(params)
                full_params["epoch"] = epoch
                params_with_epoch.append(full_params)
                mean_scores.append(float(score))
        self.best_score_, self.best_index_, self.best_params_ = pick_params(
            params_with_epoch, mean_scores, self.maximize
        )
        self.cv_results_ = {"params": params_with_epoch, "mean_test_score": mean_scores}
        if self.refit:
            self.best_estimator_ = deepcopy(self.estimator)
            best = {k: v for k, v in self.best_params_.items() if k != "epoch"}
            if hasattr(self.best_estimator_, "set_params"):
                self.best_estimator_.set_params(**best)
            else:
                for key, value in best.items():
                    setattr(self.best_estimator_, key, value)
            train_idx, test_idx = splits[0]
            self.best_estimator_.fit(
                X[train_idx], y[train_idx], X[test_idx], y[test_idx]
            )
        return self

    def predict(self, X):
        return self.best_estimator_.predict(X)
