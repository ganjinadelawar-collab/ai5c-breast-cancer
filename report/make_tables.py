"""Turn the CSV/JSON results into LaTeX table bodies so the paper cannot drift from the code."""
import json
from pathlib import Path

import pandas as pd

R = Path(__file__).resolve().parents[1] / "results"
main = pd.read_csv(R / "main_comparison.csv")
cv = pd.read_csv(R / "cv_comparison.csv").set_index("model")
abl = pd.read_csv(R / "ablation.csv").set_index("variant")
summary = json.loads((R / "summary.json").read_text())

out = []

# Table: main comparison on the test set
rows = []
for r in main.itertuples():
    name = r.model + (r" \textbf{(selected)}" if r.model == summary["selected_model"] else "")
    c = cv.loc[r.model]
    rows.append(f"{name} & {r.test_accuracy:.3f} & {r.test_precision:.3f} & {r.test_recall:.3f} & "
                f"{r.test_f1:.3f} & {r.test_roc_auc:.3f} & {r.test_fn}/{r.test_fp} & "
                f"{c.f1_mean:.3f}$\\pm${c.f1_std:.3f} \\\\")
out.append("\\newcommand{\\maintable}{" + "\n".join(rows) + "}")

# Table: ablation
def arow(label, key):
    a = abl.loc[key]
    return (f"{label} & {a.f1_mean:.3f}$\\pm${a.f1_std:.3f} & {a.recall_mean:.3f} & "
            f"{a.roc_auc_mean:.3f} \\\\")

lines = []
for m in ("Logistic regression", "k-NN", "SVM (RBF)", "MLP"):
    lines.append(arow(f"{m}, standardised", f"{m} + scaling"))
    lines.append(arow(f"{m}, raw features", f"{m}, raw features"))
lines.append("\\midrule")
for label, key in (("Mean features only (10)", "mean only"), ("Error features only (10)", "error only"),
                   ("Worst features only (10)", "worst only"), ("Mean + worst (20)", "mean + worst"),
                   ("All features (30)", "all 30 features")):
    lines.append(arow(label, key))
lines.append("\\midrule")
lines.append(arow("Logistic regr., no class weights", "no weighting"))
lines.append(arow("Logistic regr., balanced weights", "balanced weights"))
out.append("\\newcommand{\\ablationtable}{" + "\n".join(lines) + "}")

coef = pd.read_csv(R / "top_coefficients.csv")
out.append("\\newcommand{\\coeftable}{" + "\n".join(
    f"{r.feature} & {r.coefficient:+.2f} \\\\" for r in coef.itertuples()) + "}")
(Path(__file__).parent / "tables.tex").write_text("\n".join(out) + "\n")
print("tables.tex written")
