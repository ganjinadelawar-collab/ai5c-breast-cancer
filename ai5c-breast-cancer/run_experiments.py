"""Run the whole study and write tables, figures and a JSON summary into results/.

Usage:  python run_experiments.py [--out results]
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

import numpy as np
import sklearn

sys.path.insert(0, str(Path(__file__).parent / "src"))

from bcd import experiments as ex  # noqa: E402
from bcd import plots  # noqa: E402
from bcd.data import data_summary, load_wdbc, split_data  # noqa: E402


def main(out_dir: Path) -> None:
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    X, y = load_wdbc()
    splits = split_data(X, y)
    summary = {"data": data_summary(X, y),
               "split_sizes": {k: int(len(v[0])) for k, v in splits.items()},
               "split_malignant": {k: int(v[1].sum()) for k, v in splits.items()},
               "environment": {"python": platform.python_version(),
                               "scikit-learn": sklearn.__version__,
                               "numpy": np.__version__}}

    print("Main comparison (tuning every model) ...")
    main_result = ex.run_main_comparison(splits)
    table, fitted, best_name = main_result["table"], main_result["fitted"], main_result["best_name"]
    table.to_csv(out_dir / "main_comparison.csv", index=False)
    best = fitted[best_name]
    summary["selected_model"] = best_name
    summary["selected_params"] = table.loc[table.model == best_name, "best_params"].iloc[0]
    summary["rule_baseline_feature"] = X.columns[fitted["Single-feature rule"][-1].feature_]
    summary["test_confidence_intervals"] = ex.test_confidence_intervals(best, splits)

    print("Repeated cross-validation of every model ...")
    ex.cross_validated_comparison(fitted, X, y).to_csv(out_dir / "cv_comparison.csv", index=False)

    print("Threshold study ...")
    summary["threshold_study"] = ex.threshold_study(best, splits)

    print("Ablations (repeated cross-validation) ...")
    ablation = ex.run_ablations(fitted, best_name, X, y)
    ablation.to_csv(out_dir / "ablation.csv", index=False)

    print("Error analysis ...")
    errors = ex.out_of_fold_errors(best, X, y)
    errors["cases"].to_csv(out_dir / "error_cases.csv", index=False)
    summary["out_of_fold_metrics"] = errors["metrics"]
    summary["error_summary"] = ex.error_summary(errors["cases"], X, y)

    ex.top_coefficients(best, X.columns).to_csv(out_dir / "top_coefficients.csv", index=False)

    print("Learning curve and figures ...")
    sizes, train_scores, val_scores = ex.compute_learning_curve(best, X, y)
    X_test, y_test = splits["test"]
    plots.plot_confusion(
        np.array([[table.loc[table.model == best_name, "test_tn"].iloc[0],
                   table.loc[table.model == best_name, "test_fp"].iloc[0]],
                  [table.loc[table.model == best_name, "test_fn"].iloc[0],
                   table.loc[table.model == best_name, "test_tp"].iloc[0]]]),
        f"{best_name}, test set", fig_dir / "confusion_matrix.png")
    roc_names = [best_name, "Logistic regression", "Random forest", "Single-feature rule"]
    plots.plot_roc(fitted, list(dict.fromkeys(roc_names)), X_test, y_test, fig_dir / "roc.png")
    plots.plot_learning_curve(sizes, train_scores, val_scores, fig_dir / "learning_curve.png")
    plots.plot_ablation(ablation, fig_dir / "ablation.png")
    plots.plot_feature_boxes(X, y, ["mean radius", "mean concave points", "worst texture",
                                    "worst area"], fig_dir / "feature_boxes.png")
    plots.plot_score_distribution(errors["proba"], y, summary["threshold_study"]["threshold"],
                                  fig_dir / "score_distribution.png")

    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(f"Done. Selected model: {best_name}. Results written to {out_dir}/")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results"))
    main(parser.parse_args().out)
