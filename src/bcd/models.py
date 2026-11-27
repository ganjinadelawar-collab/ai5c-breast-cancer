"""Model definitions, hyper-parameter grids and the non-AI threshold baseline."""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .data import RANDOM_STATE


class SingleFeatureThreshold(BaseEstimator, ClassifierMixin):
    """A hand-rule baseline: call a tumour malignant if one measurement is large enough.

    It mimics what a simple non-AI screening rule would do. The single best feature and
    its cut-off are picked on the training data by balanced accuracy.
    """

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        best = (-1.0, 0, 0.0)  # (balanced accuracy, feature index, threshold)
        for j in range(X.shape[1]):
            values = np.unique(X[:, j])
            cuts = (values[:-1] + values[1:]) / 2.0
            for cut in cuts:
                pred = X[:, j] > cut
                tpr = pred[y == 1].mean()
                tnr = (~pred[y == 0]).mean()
                score = (tpr + tnr) / 2.0
                if score > best[0]:
                    best = (score, j, cut)
        _, self.feature_, self.threshold_ = best
        self.scale_ = X[:, self.feature_].std() or 1.0
        return self

    def decision_function(self, X):
        X = np.asarray(X, dtype=float)
        return (X[:, self.feature_] - self.threshold_) / self.scale_

    def predict(self, X):
        return (self.decision_function(X) > 0).astype(int)


def _scaled(estimator, scale: bool = True) -> Pipeline:
    """Wrap an estimator in a pipeline, optionally with standardisation first."""
    steps = [("scale", StandardScaler())] if scale else []
    steps.append(("clf", estimator))
    return Pipeline(steps)


def baseline_models() -> dict:
    """Reference points every real model has to beat."""
    return {
        "Majority class": Pipeline([("clf", DummyClassifier(strategy="prior"))]),
        "Single-feature rule": Pipeline([("clf", SingleFeatureThreshold())]),
    }


def candidate_models() -> dict:
    """Return {name: (pipeline, parameter grid)} for the six learning algorithms."""
    return {
        "Logistic regression": (
            _scaled(LogisticRegression(max_iter=5000, random_state=RANDOM_STATE)),
            {"clf__C": [0.01, 0.1, 1, 10, 100]},
        ),
        "k-NN": (
            _scaled(KNeighborsClassifier()),
            {"clf__n_neighbors": [3, 5, 7, 11, 15], "clf__weights": ["uniform", "distance"]},
        ),
        "SVM (RBF)": (
            _scaled(CalibratedClassifierCV(SVC(kernel="rbf", random_state=RANDOM_STATE),
                                           ensemble=False)),  # adds predict_proba
            {"clf__estimator__C": [0.1, 1, 10, 100],
             "clf__estimator__gamma": ["scale", 0.003, 0.01, 0.03]},
        ),
        "Random forest": (
            _scaled(RandomForestClassifier(random_state=RANDOM_STATE), scale=False),
            {"clf__n_estimators": [200, 500], "clf__max_depth": [None, 5, 10],
             "clf__min_samples_leaf": [1, 3]},
        ),
        "Gradient boosting": (
            _scaled(GradientBoostingClassifier(random_state=RANDOM_STATE), scale=False),
            {"clf__n_estimators": [100, 300], "clf__learning_rate": [0.03, 0.1],
             "clf__max_depth": [2, 3]},
        ),
        "MLP": (
            _scaled(MLPClassifier(max_iter=2000, early_stopping=False,
                                  random_state=RANDOM_STATE)),
            {"clf__hidden_layer_sizes": [(16,), (32,), (32, 16)],
             "clf__alpha": [1e-4, 1e-2, 1e-1]},
        ),
    }


def unscaled_variant(pipeline: Pipeline) -> Pipeline:
    """Return a copy of a fitted-or-unfitted pipeline with its scaling step removed."""
    from sklearn.base import clone

    steps = [(name, clone(step)) for name, step in pipeline.steps if name != "scale"]
    return Pipeline(steps)
