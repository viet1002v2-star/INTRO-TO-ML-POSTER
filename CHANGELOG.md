# Changelog

## v0.5.0: Methodology corrections
- The 3×IQR range check is now a pipeline step (`common.FenceToNaN`) fitted on each training fold, bootstrap sample and re-split. Before, it was fitted once on the training partition.
- `extra.py`: each of the 300 re-splits fits its own cleaning.
- `eda.py` and `eda2.py` explore the training partition only. Before, they read all 456 rows.
- The results were regenerated: all coursework numbers are unchanged (254 × 50 fold AUCs identical). Every decision taken during exploration holds on training rows alone.

## v0.4.0: Outlier extension (retrospective import)
- Adds the DELETE condition, calibration (Brier, log-loss, reliability diagrams computed per repeat) and a controlled redundancy ablation with synthetic corruption.

## v0.3.0: Outlier sensitivity study (retrospective import)
- Compares RAW, CLEAN, DROP and CLIP across 5 models on paired folds (Nadeau–Bengio tests with Holm correction).
- Adds coefficient stability, correlation and PCA, a synthetic stress test and a mechanism check.
- Paths were adapted to the repository layout; the code and outputs are otherwise as produced.

## v0.2.0: L1 vs L2 (retrospective import)
- Adds a paired corrected test of L1 vs L2 logistic regression and coefficient stability over 1000 shared bootstraps.

## v0.1.0: Coursework pipeline (retrospective import)
- Split first (stratified 80/20), then 254 settings from 9 learner families evaluated with 5-fold × 10-repeat CV on the training partition.
- The final model is chosen by interpretability among the settings not significantly worse than the best, with an out-of-fold Youden threshold and a single test evaluation.
- The code and outputs are as produced before version control.
