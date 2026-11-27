"""Data loading, feature grouping and train/validation/test splitting."""
from __future__ import annotations

import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42

# In scikit-learn's copy of WDBC, 0 = malignant and 1 = benign. We flip the label so
# that 1 = malignant, because malignant is the class we most care about finding.
POSITIVE_LABEL = "malignant"


def load_wdbc() -> tuple[pd.DataFrame, pd.Series]:
    """Return features X (569 x 30) and labels y (1 = malignant, 0 = benign)."""
    bunch = load_breast_cancer(as_frame=True)
    X = bunch.data.copy()
    y = (bunch.target == 0).astype(int).rename("malignant")
    return X, y


def feature_groups(columns) -> dict[str, list[str]]:
    """Group the 30 columns into the three statistics WDBC computes per measurement."""
    return {
        "mean": [c for c in columns if c.startswith("mean ")],
        "error": [c for c in columns if c.endswith(" error")],
        "worst": [c for c in columns if c.startswith("worst ")],
    }


def split_data(X: pd.DataFrame, y: pd.Series, seed: int = RANDOM_STATE) -> dict:
    """Stratified 60 / 20 / 20 split into train, validation and test sets."""
    X_train, X_rest, y_train, y_rest = train_test_split(
        X, y, test_size=0.4, stratify=y, random_state=seed
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_rest, y_rest, test_size=0.5, stratify=y_rest, random_state=seed
    )
    return {
        "train": (X_train, y_train),
        "val": (X_val, y_val),
        "test": (X_test, y_test),
    }


def data_summary(X: pd.DataFrame, y: pd.Series) -> dict:
    """Basic facts about the dataset that the report quotes."""
    return {
        "n_samples": int(len(X)),
        "n_features": int(X.shape[1]),
        "n_malignant": int(y.sum()),
        "n_benign": int((1 - y).sum()),
        "missing_values": int(X.isna().sum().sum()),
        "duplicate_rows": int(X.duplicated().sum()),
    }
