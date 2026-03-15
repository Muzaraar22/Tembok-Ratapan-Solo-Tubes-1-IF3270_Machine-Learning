import numpy as np
import pandas as pd


def _to_binary_target(series):
    if series.dtype == object or pd.api.types.is_string_dtype(series):
        return (series.astype(str).str.strip().str.lower() == "placed").astype(float)

    unique_values = set(pd.Series(series).dropna().unique().tolist())
    if unique_values.issubset({0, 1, 0.0, 1.0}):
        return series.astype(float)

    raise ValueError("Target column is not binary and not a placement_status string label.")


def load_and_split_binary_classification(
    data_path,
    target_col="placement_status",
    train_ratio=0.8,
    val_ratio=0.1,
    seed=42,
):
    if train_ratio <= 0 or val_ratio <= 0 or train_ratio + val_ratio >= 1:
        raise ValueError("Use train_ratio > 0, val_ratio > 0, and train_ratio + val_ratio < 1.")

    df = pd.read_csv(data_path)
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' not found in dataset.")

    y_series = _to_binary_target(df[target_col])
    X_df = pd.get_dummies(df.drop(columns=[target_col]), drop_first=True)

    X = X_df.values.astype(float)
    y = y_series.values.reshape(-1, 1).astype(float)

    n = len(X)
    idx = np.random.default_rng(seed).permutation(n)

    train_end = int(train_ratio * n)
    val_end = int((train_ratio + val_ratio) * n)

    train_idx = idx[:train_end]
    val_idx = idx[train_end:val_end]
    test_idx = idx[val_end:]

    X_train = X[train_idx]
    y_train = y[train_idx]
    X_val = X[val_idx]
    y_val = y[val_idx]
    X_test = X[test_idx]
    y_test = y[test_idx]

    mu = X_train.mean(axis=0, keepdims=True)
    sigma = X_train.std(axis=0, keepdims=True) + 1e-8

    X_train = (X_train - mu) / sigma
    X_val = (X_val - mu) / sigma
    X_test = (X_test - mu) / sigma

    return {
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test,
        "feature_names": X_df.columns.tolist(),
    }
