"""Figures for the report. All are legible in black and white (markers + line styles)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve

from .evaluate import positive_scores

plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.grid": True,
                     "grid.alpha": 0.3, "savefig.bbox": "tight", "savefig.dpi": 300})

STYLES = [("-", "o"), ("--", "s"), ("-.", "^"), (":", "D"), ((0, (5, 1)), "v"), ((0, (1, 1)), "P")]


def plot_confusion(cm: np.ndarray, title: str, path) -> None:
    fig, ax = plt.subplots(figsize=(2.6, 2.4))
    ax.imshow(cm, cmap="Greys", vmin=0, vmax=cm.max() * 1.4)
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, str(v), ha="center", va="center", fontsize=12,
                color="white" if v > cm.max() * 0.6 else "black")
    ax.set_xticks([0, 1], ["benign", "malignant"])
    ax.set_yticks([0, 1], ["benign", "malignant"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title, fontsize=8)
    ax.grid(False)
    fig.savefig(path)
    plt.close(fig)


def plot_roc(fitted: dict, names: list[str], X_test, y_test, path) -> None:
    fig, ax = plt.subplots(figsize=(3.3, 2.7))
    for k, name in enumerate(names):
        fpr, tpr, _ = roc_curve(y_test, positive_scores(fitted[name], X_test))
        style, marker = STYLES[k % len(STYLES)]
        ax.plot(fpr, tpr, linestyle=style, marker=marker, markevery=max(1, len(fpr) // 6),
                markersize=3, color="black", linewidth=1.0, label=name)
    ax.plot([0, 1], [0, 1], color="gray", linewidth=0.6)
    ax.set_xlim(0, 0.4)
    ax.set_ylim(0.6, 1.01)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate (recall)")
    ax.legend(fontsize=6, loc="lower right")
    fig.savefig(path)
    plt.close(fig)


def plot_learning_curve(sizes, train_scores, val_scores, path) -> None:
    fig, ax = plt.subplots(figsize=(3.3, 2.5))
    for scores, label, (style, marker) in ((train_scores, "Training F1", STYLES[0]),
                                           (val_scores, "Cross-validated F1", STYLES[1])):
        mean, std = scores.mean(axis=1), scores.std(axis=1)
        ax.plot(sizes, mean, linestyle=style, marker=marker, markersize=3,
                color="black", linewidth=1.0, label=label)
        ax.fill_between(sizes, mean - std, mean + std, color="gray", alpha=0.25)
    ax.set_xlabel("Training samples")
    ax.set_ylabel("F1 (malignant)")
    ax.legend(fontsize=7, loc="lower right")
    fig.savefig(path)
    plt.close(fig)


def plot_ablation(table, path) -> None:
    """Horizontal bars of cross-validated F1 for each ablation variant."""
    fig, ax = plt.subplots(figsize=(3.4, 3.6))
    labels = [f"{r.variant}" for r in table.itertuples()]
    y = np.arange(len(labels))
    hatches = {"Scaling": "//", "Features": "..", "Tuning": "xx", "Class weight": "\\\\"}
    for pos, row in zip(y, table.itertuples()):
        ax.barh(pos, row.f1_mean, xerr=row.f1_std, color="white", edgecolor="black",
                hatch=hatches[row.study], linewidth=0.8, error_kw={"elinewidth": 0.8})
    ax.set_yticks(y, labels, fontsize=6)
    ax.invert_yaxis()
    lo = max(0.0, table["f1_mean"].min() - 0.08)
    ax.set_xlim(lo, 1.0)
    ax.set_xlabel("Cross-validated F1 (mean $\\pm$ std)")
    handles = [plt.Rectangle((0, 0), 1, 1, fill=False, hatch=h, edgecolor="black")
               for h in hatches.values()]
    ax.legend(handles, hatches.keys(), fontsize=6, loc="upper center",
              bbox_to_anchor=(0.4, -0.16), ncol=4)
    fig.savefig(path)
    plt.close(fig)


def plot_feature_boxes(X, y, features: list[str], path) -> None:
    """Class-wise box plots of a few key features (z-scored so they share one axis)."""
    z = (X[features] - X[features].mean()) / X[features].std()
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    width = 0.32
    for k, (label, fill) in enumerate((("benign", "white"), ("malignant", "0.7"))):
        data = [z.loc[y == (0 if label == "benign" else 1), f] for f in features]
        pos = np.arange(len(features)) + (k - 0.5) * (width + 0.04)
        box = ax.boxplot(data, positions=pos, widths=width, patch_artist=True,
                         medianprops={"color": "black"}, flierprops={"markersize": 2})
        for patch in box["boxes"]:
            patch.set(facecolor=fill, edgecolor="black", linewidth=0.8)
        ax.plot([], [], marker="s", linestyle="", markerfacecolor=fill,
                markeredgecolor="black", label=label)
    ax.set_xticks(np.arange(len(features)), [f.replace(" ", "\n", 1) for f in features], fontsize=6)
    ax.set_ylabel("Standardised value")
    ax.legend(fontsize=6, loc="upper left")
    fig.savefig(path)
    plt.close(fig)


def plot_score_distribution(proba, y, tuned_threshold: float, path) -> None:
    """Out-of-fold predicted malignancy probability for each true class."""
    fig, ax = plt.subplots(figsize=(3.3, 2.3))
    bins = np.linspace(0, 1, 21)
    ax.hist(proba[np.asarray(y) == 0], bins=bins, histtype="step", color="black",
            linewidth=1.2, label="benign")
    ax.hist(proba[np.asarray(y) == 1], bins=bins, histtype="step", color="black",
            linewidth=1.2, hatch="///", label="malignant")
    ax.axvline(0.5, color="black", linestyle="--", linewidth=0.9, label="default 0.50")
    ax.axvline(tuned_threshold, color="black", linestyle=":", linewidth=1.3,
               label=f"tuned {tuned_threshold:.2f}")
    ax.set_yscale("log")
    ax.set_xlabel("Predicted probability of malignancy (out-of-fold)")
    ax.set_ylabel("Cases (log scale)")
    ax.legend(fontsize=6, loc="upper center")
    fig.savefig(path)
    plt.close(fig)
