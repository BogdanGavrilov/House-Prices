import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Фильтрация выбросов
# ---------------------------------------------------------------------------

def remove_outliers(X: pd.DataFrame, y: pd.Series):
    """
    Remove outliers based on GrLivArea vs SalePrice relationship.

    Parameters
    ----------
    X : pd.DataFrame
        Feature matrix.
    y : pd.Series
        Target values.

    Returns
    -------
    tuple
        Filtered X and y.
    """
    if "GrLivArea" not in X.columns:
        return X, y

    # Большие дома по аномально низкой цене — вероятно нетипичные продажи
    condition = (X["GrLivArea"] > 4000) & (y < 300000)
    return X.loc[~condition].copy(), y.loc[~condition].copy()


# ---------------------------------------------------------------------------
# Трансформация таргета
# ---------------------------------------------------------------------------

def transform_target(y: pd.Series, use_log: bool = True) -> pd.Series:
    """
    Apply log1p to the target to make its distribution closer to normal.
    log1p(x) = log(1 + x), safe for zero values.
    """
    if use_log:
        return np.log1p(y)
    return y


def inverse_transform_target(y_pred, use_log: bool = True):
    """Reverse log1p: expm1(x) = exp(x) - 1."""
    if use_log:
        return np.expm1(y_pred)
    return y_pred


# ---------------------------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------------------------

def add_basic_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add handcrafted features.
    Extend this function when adapting the pipeline to a new dataset.
    """
    df = df.copy()

    # Суммарная площадь: подвал + 1й этаж + 2й этаж
    total_sf_cols = ["TotalBsmtSF", "1stFlrSF", "2ndFlrSF"]
    if all(col in df.columns for col in total_sf_cols):
        df["TotalSF"] = df["TotalBsmtSF"] + df["1stFlrSF"] + df["2ndFlrSF"]

    return df
