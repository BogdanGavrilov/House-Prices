import pandas as pd

from src.features import add_basic_features


def drop_id_column(X_train: pd.DataFrame, X_test: pd.DataFrame, id_col: str):
    """Drop identifier column — it carries no predictive signal."""
    X_train = X_train.drop(columns=[id_col], errors="ignore").copy()
    X_test = X_test.drop(columns=[id_col], errors="ignore").copy()
    return X_train, X_test


def cast_numeric_to_categorical(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert numeric-coded columns to string so they get one-hot encoded
    instead of being treated as continuous variables.
    Adapt this list when working with a new dataset.
    """
    df = df.copy()
    categorical_num_cols = ["MSSubClass", "OverallCond", "YrSold", "MoSold"]
    for col in categorical_num_cols:
        if col in df.columns:
            df[col] = df[col].astype(str)
    return df


def fill_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fill missing values using domain knowledge:
      - "None"  — feature is absent (no garage, no basement, etc.)
      - 0       — numeric measure of an absent feature
      - mode    — rare missing values in mostly-complete columns
      - median by Neighborhood — for LotFrontage (correlated with location)

    Adapt the column lists when working with a new dataset.
    """
    df = df.copy()

    # Отсутствие объекта (нет гаража, подвала и т.д.) — кодируем как "None"
    none_cols = [
        "PoolQC", "MiscFeature", "Alley", "Fence", "FireplaceQu",
        "GarageType", "GarageFinish", "GarageQual", "GarageCond",
        "BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1", "BsmtFinType2",
        "MasVnrType",
    ]
    for col in none_cols:
        if col in df.columns:
            df[col] = df[col].fillna("None")

    # Числовые характеристики отсутствующего объекта → 0
    zero_cols = [
        "GarageYrBlt", "GarageArea", "GarageCars",
        "BsmtFinSF1", "BsmtFinSF2", "BsmtUnfSF", "TotalBsmtSF",
        "BsmtFullBath", "BsmtHalfBath", "MasVnrArea",
    ]
    for col in zero_cols:
        if col in df.columns:
            df[col] = df[col].fillna(0)

    # Редкие пропуски в почти полных столбцах → мода
    mode_cols = [
        "MSZoning", "Electrical", "KitchenQual",
        "Exterior1st", "Exterior2nd", "SaleType", "Functional", "Utilities",
    ]
    for col in mode_cols:
        if col in df.columns and df[col].isna().any():
            df[col] = df[col].fillna(df[col].mode()[0])

    # LotFrontage коррелирует с районом — заполняем медианой по Neighborhood
    if "LotFrontage" in df.columns:
        df["LotFrontage"] = df.groupby("Neighborhood")["LotFrontage"].transform(
            lambda x: x.fillna(x.median())
        )
        df["LotFrontage"] = df["LotFrontage"].fillna(df["LotFrontage"].median())

    return df


def encode_features(df: pd.DataFrame) -> pd.DataFrame:
    """One-hot encode all remaining categorical columns."""
    return pd.get_dummies(df)


def preprocess_features(X_train: pd.DataFrame, X_test: pd.DataFrame, id_col: str):
    """
    Full preprocessing pipeline.

    Train and test are concatenated before transformation to guarantee
    identical columns after one-hot encoding. After encoding they are split
    back and aligned so test gets exactly the same columns as train.
    """
    X_train, X_test = drop_id_column(X_train, X_test, id_col=id_col)

    train_rows = X_train.shape[0]

    # Объединяем, чтобы one-hot encoding дал одинаковые столбцы для train и test
    full_df = pd.concat([X_train, X_test], axis=0).reset_index(drop=True)

    full_df = cast_numeric_to_categorical(full_df)
    full_df = fill_missing_values(full_df)
    full_df = add_basic_features(full_df)
    full_df = encode_features(full_df)

    X_train_processed = full_df.iloc[:train_rows].copy()
    X_test_processed = full_df.iloc[train_rows:].copy()

    # align гарантирует, что test не содержит лишних столбцов и заполняет недостающие нулями
    X_train_processed, X_test_processed = X_train_processed.align(
        X_test_processed, join="left", axis=1, fill_value=0
    )

    return X_train_processed, X_test_processed
