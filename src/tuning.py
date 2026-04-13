from __future__ import annotations

from typing import Any, Dict

import pandas as pd
from sklearn.model_selection import RandomizedSearchCV

from src.models import get_model_by_name


def get_param_distributions(model_name: str) -> Dict[str, list]:
    """
    Return parameter distributions for RandomizedSearchCV.

    Notes
    -----
    For models wrapped in sklearn pipelines, parameter names must be prefixed
    with the pipeline step name, e.g. 'ridge__alpha'.
    """
    if model_name == "ridge":
        return {
            "ridge__alpha": [0.1, 1.0, 3.0, 5.0, 10.0, 20.0, 50.0],
        }

    if model_name == "lasso":
        return {
            "lasso__alpha": [0.0001, 0.0003, 0.0005, 0.001, 0.003, 0.005],
        }

    if model_name == "elasticnet":
        return {
            "elasticnet__alpha": [0.0001, 0.0003, 0.0005, 0.001, 0.003],
            "elasticnet__l1_ratio": [0.7, 0.8, 0.85, 0.9, 0.95],
        }

    if model_name == "lightgbm":
        return {
            "n_estimators": [500, 1000, 1500, 2000, 3000],
            "learning_rate": [0.003, 0.005, 0.01, 0.02, 0.03],
            "num_leaves": [15, 31, 63, 127],
            "max_depth": [-1, 3, 5, 7, 9],
            "min_child_samples": [5, 10, 20, 30, 50],
            "subsample": [0.6, 0.7, 0.8, 0.9, 1.0],
            "colsample_bytree": [0.6, 0.7, 0.8, 0.9, 1.0],
            "reg_alpha": [0.0, 0.01, 0.1, 0.5, 1.0],
            "reg_lambda": [0.0, 0.01, 0.1, 0.5, 1.0],
        }

    raise ValueError(f"No parameter distributions defined for model '{model_name}'.")


def tune_model(
    model_name: str,
    X: pd.DataFrame,
    y: pd.Series,
    n_folds: int,
    random_state: int,
    n_iter: int = 20,
    verbose: int = 1,
):
    """
    Tune a model with RandomizedSearchCV and return the fitted search object.
    """
    estimator = get_model_by_name(model_name=model_name, random_state=random_state)
    param_distributions = get_param_distributions(model_name)

    search = RandomizedSearchCV(
        estimator=estimator,
        param_distributions=param_distributions,
        n_iter=n_iter,
        scoring="neg_mean_squared_error",
        cv=n_folds,
        random_state=random_state,
        n_jobs=-1,
        verbose=verbose,
        refit=True,
    )

    search.fit(X, y)
    return search


def search_results_to_dataframe(search) -> pd.DataFrame:
    """
    Convert RandomizedSearchCV results to a compact dataframe.
    """
    results = pd.DataFrame(search.cv_results_).copy()

    keep_cols = [
        "rank_test_score",
        "mean_test_score",
        "std_test_score",
        "params",
    ]
    results = results[keep_cols].sort_values("rank_test_score").reset_index(drop=True)

    # Convert neg MSE to RMSE for readability
    results["cv_rmse_mean"] = (-results["mean_test_score"]) ** 0.5
    results["cv_rmse_std_proxy"] = results["std_test_score"]

    return results