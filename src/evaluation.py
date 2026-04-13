import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, cross_val_score


def rmse_cv(model, X, y, n_folds: int = 5, random_state: int = 42) -> np.ndarray:
    """
    Return per-fold RMSE scores via cross-validation.

    sklearn's cross_val_score returns negative MSE (neg_mean_squared_error),
    so we negate and take sqrt to get RMSE per fold.
    """
    cv = KFold(n_splits=n_folds, shuffle=True, random_state=random_state)
    scores = np.sqrt(
        -cross_val_score(model, X, y, scoring="neg_mean_squared_error", cv=cv)
    )
    return scores


def evaluate_models(models: dict, X, y, n_folds: int = 5, random_state: int = 42) -> pd.DataFrame:
    """
    Run CV for every model in the registry and return a sorted comparison table.
    Results are sorted ascending by cv_rmse_mean — best model is at index 0.
    """
    results = []
    for model_name, model in models.items():
        scores = rmse_cv(model=model, X=X, y=y, n_folds=n_folds, random_state=random_state)
        results.append({
            "model_name": model_name,
            "cv_rmse_mean": scores.mean(),
            "cv_rmse_std": scores.std(),
        })

    return pd.DataFrame(results).sort_values("cv_rmse_mean").reset_index(drop=True)
