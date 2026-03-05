# GridSearchEpoch

Minimal epoch-aware grid search for DL-like estimators.

`GridSearchEpochCV` behaves like sklearn `GridSearchCV`, but treats epoch as an
implicit hyperparameter. Allows to optimize epochs as part of grid search
without refitting for each epoch value in grid (like sklearn and skorch).

Estimator requirements:
- `fit(X, y, X_val, y_val)`
- `get_val_scores()` -> list/array of validation scores per epoch

Example:
```python
from GridSearchEpoch import GridSearchEpochCV

search = GridSearchEpochCV(model, {"lr": [1e-2, 1e-3], "width": [32, 64]})
search.fit(X, y, splits)
print(search.best_params_)  # includes "epoch"
```

Runnable demo: `python scripts/main.py`

Example CV curves:

![Moons CV scores](moons_cv_scores.png)
