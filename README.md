# Predicting Localised Infrastructure Failure

CSCU9M5 — Introduction to Machine Learning coursework and supplementary experimental study.

This project investigates machine learning classifiers for predicting localised infrastructure failure using a dataset of 456 city blocks.

**[View the final coursework poster](poster/assign_ml.pdf)**

## Main Results

| Metric | Result |
|---|---|
| Final model | L2 Logistic Regression (C = 1) |
| Configurations evaluated | 254 across 9 model families |
| Cross-validation | 5 folds × 10 repeats |
| Mean CV AUC | 0.963 |
| Test AUC | 0.996 |
| Test accuracy | 96.7% |
| Sensitivity | 94.1% |
| Specificity | 98.3% |
| Median AUC across 300 re-splits | 0.974 |

The initial exploratory analysis accessed the full dataset. Subsequent analyses were repeated on the training partition and supported the same methodological decisions. The final model was evaluated on the designated test partition.

## Repository Structure

- `data/` — Input dataset.
- `src/` — Main machine learning pipeline, exploratory analysis, model selection and robustness checks.
- `experiments/outlier_sensitivity/` — Outlier treatment, coefficient stability and synthetic stress tests.
- `experiments/outlier_extension/` — Deletion, calibration and redundancy ablation experiments.
- `experiments/data_quality/` — Cross-feature investigation and imputation comparisons.
- `results/` — Experimental outputs, statistical comparisons and figures.
- `reports/supplementary_study.md` — Supplementary experimental report.
- `poster/assign_ml.pdf` — Final A3 landscape poster.
- `requirements.txt` — Recorded Python dependencies.
- `CHANGELOG.md` — Project development history.

## Reproduction

Install the recorded dependencies:

    python -m pip install -r requirements.txt

Run the scripts from the repository root in their documented order. Use a fresh output directory to avoid reusing cached cross-validation results.

### Main pipeline

    mkdir rerun_results
    python -I src/eda.py data/urbandata.csv
    python -I src/eda2.py data/urbandata.csv
    python -I src/run_cv.py data/urbandata.csv rerun_results
    python -I src/final.py data/urbandata.csv rerun_results
    python -I src/extra.py data/urbandata.csv rerun_results
    python -I src/l1_vs_l2.py data/urbandata.csv rerun_results

### Supplementary experiments

    python -I experiments/outlier_sensitivity/outlier_sensitivity.py data/urbandata.csv rerun_results
    python -I experiments/outlier_sensitivity/outlier_mechanism.py data/urbandata.csv rerun_results
    python -I experiments/outlier_sensitivity/outlier_figures.py rerun_results
    python -I experiments/outlier_extension/outlier_extension.py data/urbandata.csv rerun_results
    python -I experiments/outlier_extension/outlier_ext_figures.py rerun_results
    python -I experiments/data_quality/data_quality.py data/urbandata.csv rerun_results
    python -I experiments/data_quality/imputation_check.py data/urbandata.csv rerun_results

Minor numerical differences may occur because of stochastic solvers and differences in dependency versions.

The final poster is distributed as a compiled PDF. Automated poster compilation is no longer maintained.

## Provenance

- Versions v0.1–v0.4 were retrospectively imported from saved development snapshots. Their commit dates represent import dates rather than original development dates.
- The supplementary experiments extend beyond the coursework requirements.
- Parts of the code and analysis were developed with the assistance of Claude (Anthropic).