# Changelog

## v1.0.0: Final poster
- Adds the coursework poster: `poster/poster_template.tex`, the generators (`figs.py`,
  `model_table.py`, `build_poster.py`), `check_numbers.py` and the compiled `poster.pdf`.
  - `check_numbers.py` recomputes every number on the poster from `results/` and asserts that it appears in the TeX source.
  - Earlier poster drafts were not version-controlled. This is the final version.
- Wording now matches the evidence:
  - "ties the best" becomes "no family is significantly better";
  - "season drives it" becomes "leans heavily on season";
  - "not identifiable" is removed;
  - "entry error" becomes "suspected entry error";
  - "lucky split" becomes "optimistic split";
  - "no inspector effect" becomes "no detectable inspector effect".
- Content changes:
  - Methodology states the fold-fitted range check and the Youden threshold.
  - Data preparation adds the cross-feature check: debris implies 31.3 and 32.1, a residual above 90 SD.
  - Insights adds the outlier result: AUC .960 vs .963 (p = .64), but the coefficient goes from +.43 to −.03.
  - Reference [8] (Tukey 1977) is added.
- `run_all.sh` gains a `poster` stage.

## v0.7.0: Reproducibility audit
- Adds `run_all.sh` (rebuilds every result from `data/urbandata.csv`), a pinned `requirements.txt` and a full README.
- A clean rerun from a fresh checkout reproduces the whole coursework pipeline and all LR-L2, DT, NN and GB results exactly.
- L1 logistic regression (`saga`, unseeded) is not bit-reproducible. The differences are ≤ 3 × 10⁻⁵ in fold metrics and do not affect any poster number.
- Details are in `reports/supplementary_study.md`; the file-by-file comparison is in `results/reproducibility_check.csv`.

## v0.6.0: Data-quality investigation
- `experiments/data_quality/data_quality.py` shows that the two 91.16 values sit more than 90 residual SD from what `surface_debris` (r = .97) implies. They are classed as suspected gross errors; their source cannot be determined.
- Negative result: their identical full-precision value is *not* evidence of a placeholder, because exact repeats cover 22 % of the column.
- `imputation_check.py` shows that median and regression imputation give the same results (largest |ΔAUC| = 0.0002; 0 of 15 tests significant).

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
