"""All experiments reported in the paper: main comparison, ablations, error analysis."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import f1_score, fbeta_score, recall_score
from sklearn.model_selection import (GridSearchCV, RepeatedStratifiedKFold,
                                     StratifiedKFold, cross_val_predict,
                                     cross_validate, learning_curve)

from .data import RANDOM_STATE, feature_groups
from .evaluate import (bootstrap_ci, classification_metrics, positive_scores)
from .models import baseline_models, candidate_models, unscaled_variant

TUNING_CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)


def run_main_comparison(splits: dict) -> dict:
    """Tune every model on the training set, then score it on validation and test.

    Model selection uses validation ROC-AUC only; the test set is read once for the
    final numbers.
    """
    X_train, y_train = splits["train"]
    rows, fitted = [], {}

    def score_model(name, model, fit_seconds, best_params=None, cv_auc=None):
        entry = {"model": name, "fit_seconds": fit_seconds, "cv_auc": cv_auc,
                 "best_params": best_params}
        for part in ("val", "test"):
            X_part, y_part = splits[part]
            pred = model.predict(X_part)
            metrics = classification_metrics(y_part, pred, positive_scores(model, X_part))
            entry.update({f"{part}_{k}": v for k, v in metrics.items()})
        rows.append(entry)
        fitted[name] = model

    for name, pipeline in baseline_models().items():
        start = time.perf_counter()
        pipeline.fit(X_train, y_train)
        score_model(name, pipeline, time.perf_counter() - start)

    for name, (pipeline, grid) in candidate_models().items():
        search = GridSearchCV(pipeline, grid, scoring="roc_auc", cv=TUNING_CV,
                              n_jobs=-1, refit=True)
        start = time.perf_counter()
        search.fit(X_train, y_train)
        elapsed = time.perf_counter() - start
        params = {k.replace("clf__", "").replace("estimator__", ""): v for k, v in search.best_params_.items()}
        score_model(name, search.best_estimator_, elapsed, params, search.best_score_)

    table = pd.DataFrame(rows)
    learners = table[~table["model"].isin(baseline_models())].copy()
    # Ties on validation ROC-AUC and F1 go to the simpler model: candidate_models() is
    # ordered from simplest to most complex, so a lower rank wins.
    learners["complexity_rank"] = range(len(learners))
    best_name = learners.sort_values(
        ["val_roc_auc", "val_f1", "complexity_rank"], ascending=[False, False, True]
    ).iloc[0]["model"]
    return {"table": table, "fitted": fitted, "best_name": best_name}


def test_confidence_intervals(model, splits: dict) -> dict:
    """Bootstrap 95 % intervals on the test set for the selected model."""
    X_test, y_test = splits["test"]
    pred = model.predict(X_test)
    return {
        "accuracy": bootstrap_ci(y_test, pred, lambda a, b: float((a == b).mean())),
        "recall": bootstrap_ci(y_test, pred, lambda a, b: recall_score(a, b, zero_division=0)),
        "f1": bootstrap_ci(y_test, pred, lambda a, b: f1_score(a, b, zero_division=0)),
    }


def threshold_study(model, splits: dict) -> dict:
    """Pick a lower decision threshold on validation data that favours recall (F2)."""
    X_val, y_val = splits["val"]
    X_test, y_test = splits["test"]
    grid = np.round(np.arange(0.05, 0.96, 0.01), 2)
    val_scores = positive_scores(model, X_val)
    f2 = [fbeta_score(y_val, val_scores >= t, beta=2) for t in grid]
    # Among ties, prefer the threshold closest to 0.5 for stability.
    best_value = max(f2)
    tied = [t for t, s in zip(grid, f2) if s == best_value]
    chosen = float(min(tied, key=lambda t: abs(t - 0.5)))
    test_scores = positive_scores(model, X_test)
    out = {"threshold": chosen}
    for label, cut in (("default", 0.5), ("tuned", chosen)):
        out[label] = classification_metrics(y_test, (test_scores >= cut).astype(int), test_scores)
    return out


def repeated_cv(pipeline, X, y, n_repeats: int = 10) -> dict:
    """Mean and std of F1, recall and ROC-AUC over repeated stratified 5-fold CV."""
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=n_repeats, random_state=RANDOM_STATE)
    scores = cross_validate(pipeline, X, y, cv=cv, n_jobs=-1,
                            scoring={"f1": "f1", "recall": "recall", "roc_auc": "roc_auc"})
    return {m: (float(np.mean(scores[f"test_{m}"])), float(np.std(scores[f"test_{m}"])))
            for m in ("f1", "recall", "roc_auc")}


def _scalar_params(pipeline) -> dict:
    """Parameters of the pipeline's steps, without the estimator objects themselves."""
    return {k: v for k, v in pipeline.get_params().items()
            if "__" in k and not hasattr(v, "get_params")}


def run_ablations(fitted: dict, best_name: str, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """Which design choices matter? Scaling, feature groups and tuning, all via CV."""
    rows = []

    def add(study, variant, result):
        rows.append({"study": study, "variant": variant,
                     **{f"{m}_mean": v[0] for m, v in result.items()},
                     **{f"{m}_std": v[1] for m, v in result.items()}})

    # 1. Feature scaling, on the tuned configuration of each scale-sensitive model.
    for name in ("Logistic regression", "k-NN", "SVM (RBF)", "MLP"):
        tuned = fitted[name]
        add("Scaling", f"{name} + scaling", repeated_cv(clone(tuned), X, y))
        add("Scaling", f"{name}, raw features", repeated_cv(unscaled_variant(tuned), X, y))

    # 2. Feature groups, using the selected model.
    best = fitted[best_name]
    groups = feature_groups(X.columns)
    subsets = {"mean only": groups["mean"], "error only": groups["error"],
               "worst only": groups["worst"], "mean + worst": groups["mean"] + groups["worst"],
               "all 30 features": list(X.columns)}
    for label, cols in subsets.items():
        add("Features", label, repeated_cv(clone(best), X[cols], y))

    # 3. Hyper-parameter tuning and class weighting, only where they change the model.
    default = clone(candidate_models()[best_name][0])
    if _scalar_params(default) != _scalar_params(best):
        add("Tuning", "library defaults", repeated_cv(default, X, y))
        add("Tuning", "grid-search tuned", repeated_cv(clone(best), X, y))
    if "clf__class_weight" in best.get_params():
        add("Class weight", "no weighting", repeated_cv(clone(best), X, y))
        add("Class weight", "balanced weights",
            repeated_cv(clone(best).set_params(clf__class_weight="balanced"), X, y))
    return pd.DataFrame(rows)


def cross_validated_comparison(fitted: dict, X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """Repeated 5-fold CV for every model: a steadier view than one 114-case test set.

    Note: hyper-parameters were chosen on the training split, so tuned models may be
    slightly optimistic here; the rule baseline is re-fitted from scratch in every fold.
    """
    rows = []
    for name, model in fitted.items():
        result = repeated_cv(clone(model), X, y)
        rows.append({"model": name, **{f"{m}_mean": v[0] for m, v in result.items()},
                     **{f"{m}_std": v[1] for m, v in result.items()}})
    return pd.DataFrame(rows)


def error_summary(cases: pd.DataFrame, X: pd.DataFrame, y: pd.Series) -> dict:
    """Compare the size of mistaken tumours with typical tumours of each class."""
    fn = cases[cases["true"] == "malignant"]
    fp = cases[cases["true"] == "benign"]
    return {
        "n_false_negative": int(len(fn)), "n_false_positive": int(len(fp)),
        "median_radius_malignant": float(X.loc[y == 1, "mean radius"].median()),
        "median_radius_benign": float(X.loc[y == 0, "mean radius"].median()),
        "median_radius_false_negative": float(fn["mean_radius"].median()),
        "median_radius_false_positive": float(fp["mean_radius"].median()),
        "false_negatives_below_benign_p75_radius": int(
            (fn["mean_radius"] < X.loc[y == 0, "mean radius"].quantile(0.75)).sum()),
        "median_p_false_negative": float(fn["p_malignant"].median()),
        "n_borderline_p_0.3_to_0.7": int(cases["p_malignant"].between(0.3, 0.7).sum()),
    }


def out_of_fold_errors(model, X: pd.DataFrame, y: pd.Series) -> dict:
    """10-fold out-of-fold predictions on all 569 cases, to study where the model fails."""
    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=RANDOM_STATE)
    proba = cross_val_predict(clone(model), X, y, cv=cv, method="predict_proba")[:, 1]
    pred = (proba >= 0.5).astype(int)
    wrong = pred != y.to_numpy()
    median_by_class = {c: X[y == c].median() for c in (0, 1)}
    spread = X.std()

    cases = []
    for idx in np.flatnonzero(wrong):
        true_label = int(y.iloc[idx])
        row = X.iloc[idx]
        # How far each feature sits from the median of the *true* class vs the *other* class,
        # measured in standard deviations. Positive = looks more like the other class.
        toward_other = ((row - median_by_class[true_label]) *
                        np.sign(median_by_class[1 - true_label] - median_by_class[true_label])) / spread
        cases.append({
            "index": int(X.index[idx]),
            "true": "malignant" if true_label else "benign",
            "predicted": "malignant" if pred[idx] else "benign",
            "p_malignant": float(proba[idx]),
            "mean_radius": float(row["mean radius"]),
            "worst_concave_points": float(row["worst concave points"]),
            "share_features_like_other_class": float((toward_other > 0.0).mean()),
            "mean_z_toward_other_class": float(toward_other.mean()),
        })
    metrics = classification_metrics(y, pred, proba)
    return {"cases": pd.DataFrame(cases), "metrics": metrics, "proba": proba, "pred": pred}


def top_coefficients(model, columns, k: int = 6) -> pd.DataFrame:
    """Largest standardised coefficients of a linear model (empty if it has none)."""
    final = model[-1]
    if not hasattr(final, "coef_"):
        return pd.DataFrame(columns=["feature", "coefficient"])
    coefs = pd.Series(final.coef_.ravel(), index=columns)
    top = coefs.reindex(coefs.abs().sort_values(ascending=False).index)[:k]
    return top.rename("coefficient").rename_axis("feature").reset_index()


def compute_learning_curve(model, X: pd.DataFrame, y: pd.Series):
    """Training and validation F1 as the amount of training data grows."""
    sizes, train_scores, val_scores = learning_curve(
        clone(model), X, y, train_sizes=np.linspace(0.1, 1.0, 8),
        cv=StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE),
        scoring="f1", n_jobs=-1, random_state=RANDOM_STATE)
    return sizes, train_scores, val_scores
