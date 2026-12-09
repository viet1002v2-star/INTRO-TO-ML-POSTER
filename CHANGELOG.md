# Changelog

## v0.2.0: L1 vs L2 (retrospective import)
- Adds a paired corrected test of L1 vs L2 logistic regression and coefficient stability over 1000 shared bootstraps.

## v0.1.0: Coursework pipeline (retrospective import)
- Split first (stratified 80/20), then 254 settings from 9 learner families evaluated with 5-fold × 10-repeat CV on the training partition.
- The final model is chosen by interpretability among the settings not significantly worse than the best, with an out-of-fold Youden threshold and a single test evaluation.
- The code and outputs are as produced before version control.
