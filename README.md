# Breast Cancer Diagnosis from Cell-Nucleus Measurements

AI 5C semester project, Bahria University Islamabad. Classifies a fine-needle-aspirate
tumour sample as **malignant** or **benign** from 30 numeric nucleus measurements
(Wisconsin Diagnostic Breast Cancer data, 569 cases) and compares six learning
algorithms against two baselines.

**Author:** Ganjina Delawar (01-134242-046)

## Quick start

```bash
git clone https://github.com/ganjinadelawar-collab/ai5c-breast-cancer.git
cd ai5c-breast-cancer
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python run_experiments.py        # about 2 minutes on 2 CPU cores
pytest -q                        # sanity tests
```

No download is needed: the dataset ships with scikit-learn. Everything is seeded
(`RANDOM_STATE = 42`), so reruns give the same numbers as the report.

## What the script produces (in `results/`)

| File | Content |
|---|---|
| `main_comparison.csv` | Validation and test metrics for 2 baselines + 6 models |
| `cv_comparison.csv` | Repeated 5-fold CV (10 repeats) for every model |
| `ablation.csv` | Scaling, feature-group and class-weight ablations |
| `top_coefficients.csv` | Largest standardised weights of the selected linear model |
| `error_cases.csv` | Every out-of-fold mistake with probabilities and feature statistics |
| `summary.json` | Split sizes, selected model, bootstrap CIs, threshold study |
| `figures/` | Confusion matrix, ROC curves, learning curve, ablation chart |

## Code layout

```
run_experiments.py      entry point, writes everything in results/
src/bcd/data.py         loading, feature groups, stratified 60/20/20 split
src/bcd/models.py       model pipelines, hyper-parameter grids, non-AI rule baseline
src/bcd/evaluate.py     metrics and bootstrap confidence intervals
src/bcd/experiments.py  main comparison, ablations, error analysis, learning curve
src/bcd/plots.py        black-and-white-safe figures
tests/                  pytest sanity checks (disjoint splits, baseline behaviour)
```

## Method in brief

* Split: 341 train / 114 validation / 114 test, stratified on the label.
* Every model is tuned by 5-fold grid search on the training set only (ROC-AUC).
* The final model is chosen on the validation set; the test set is read once.
* Preprocessing (standardisation) lives inside each pipeline, so it is fitted on
  training folds only and cannot leak.
* Baselines: majority class, and a single-feature threshold rule (the non-AI
  screening rule).

## Limitations

This is a classroom study on a small, clean, well-known dataset. It is not a
medical device and must not be used for clinical decisions.

## Data reference

W. N. Street, W. H. Wolberg and O. L. Mangasarian, "Nuclear feature extraction for
breast tumor diagnosis," 1993. Data via UCI Machine Learning Repository / scikit-learn.
