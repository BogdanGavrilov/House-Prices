from pathlib import Path

import pandas as pd


def load_data(train_path: Path, test_path: Path, target_col: str, id_col: str):
    """
    Load train and test data from CSV files.

    Parameters
    ----------
    train_path : Path
        Path to the training dataset.
    test_path : Path
        Path to the test dataset.
    target_col : str
        Name of the target column in the training data.
    id_col : str
        Name of the identifier column.

    Returns
    -------
    tuple
        X_train, y_train, X_test, train_ids, test_ids
    """
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    train_ids = train_df[id_col].copy()
    test_ids = test_df[id_col].copy()

    y_train = train_df[target_col].copy()
    X_train = train_df.drop(columns=[target_col])
    X_test = test_df.copy()

    return X_train, y_train, X_test, train_ids, test_ids