"""Metrics, bootstrap confidence intervals and score helpers."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)


def positive_scores(model, X) -> np.ndarray:
    """Continuous score for the malignant class (probability if available)."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def classification_metrics(y_true, y_pred, scores=None) -> dict:
    """Accuracy, precision, recall, F1, ROC-AUC and confusion counts (malignant = 1)."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    out = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }
    if scores is not None and len(np.unique(y_true)) == 2:
        out["roc_auc"] = roc_auc_score(y_true, scores)
    return out


def bootstrap_ci(y_true, y_pred, metric, n_boot: int = 2000, seed: int = 0):
    """95 % percentile bootstrap interval for a metric(y_true, y_pred)."""
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n = len(y_true)
    values = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        values.append(metric(y_true[idx], y_pred[idx]))
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)
