# Outlier sensitivity of `material_flexibility`: does redundancy protect prediction but not interpretation?

*Supplementary study to the urbandata coursework. Training partition only (n = 364); the held-out test set was not used. Code: `experiments/outlier_sensitivity/outlier_sensitivity.py`, `experiments/outlier_sensitivity/outlier_mechanism.py`, `experiments/outlier_sensitivity/outlier_figures.py`.*

## Question and short answer

**Question:** does feature redundancy protect predictive performance against extreme data errors while leaving model interpretation vulnerable?

**On this dataset, yes, with one qualification.**
- *Prediction:* no model loses a detectable amount of AUC from the two erroneous values.
- *Interpretation:* the L2 logistic-regression explanation of `material_flexibility` is overturned. Its coefficient goes from +0.43 to −0.03, and its weight moves onto `surface_debris`.
- *Qualification:* redundancy protects *training*, not *scoring*. The only measurable predictive harm appears when a model fitted on clean rows is asked to score a corrupted row.

## Design

| Item | Setting |
|---|---|
| Data | Training partition, categorical typos fixed; the two `material_flexibility` = 91.16 entries kept (0.55 % of rows, both true non-failures). |
| Conditions | **RAW**: keep the errors. **CLEAN**: 3×IQR fence, then median imputation. **DROP**: remove the variable. **CLIP**: winsorise to the fence. Fences and medians are fitted **inside every training fold / bootstrap sample**. |
| Models | LR-L1 and LR-L2 (C = 1), DT (depth 5, leaf 10), MLP (2 tanh units, α = 1), gradient boosting (rate 0.3, depth 3, 300 trees). These are the main study's selections. |
| Validation | The main study's 5-fold × 10-repeat stratified splits (seed 42), with identical model seeds, so every comparison is paired over 50 folds. |
| Inference | Nadeau–Bengio corrected t on per-fold differences (ρ = 73/291), 95 % CI, and Holm correction over all 30 condition pairs. A Bonferroni-width CI is also drawn in Fig. 1. |
| Interpretation | 1,000 bootstrap resamples, shared by every condition and both LR penalties. |

**Consistency check.** CLEAN reproduces the main study fold-for-fold for all five models (maximum absolute per-fold AUC difference = 0), even though its fences are now learned per fold. Each fold's fence (≈ 44) catches both errors.

## Results

### 1. Prediction is insensitive (Fig. 1)

| Mean CV AUC | CLEAN | RAW | DROP | CLIP |
|---|---|---|---|---|
| LR-L1 | .9642 | .9644 | .9647 | .9646 |
| LR-L2 | .9633 | .9604 | .9640 | .9634 |
| Decision tree | .9451 | .9451 | .9441 | .9451 |
| Neural net | .9666 | .9661 | .9672 | .9659 |
| Gradient boosting | .9700 | .9689 | .9687 | .9689 |

- The largest paired difference is 0.0037 (LR-L2, RAW − DROP).
- 0 of 30 comparisons are significant with the corrected test, and 0 after Holm; all Holm p-values are 1.0. The largest effect, LR-L2 RAW − CLEAN = −0.0029, has a corrected 95 % CI of [−0.0155, +0.0096].
- **A naive paired t-test would call 7 of 30 comparisons significant.** This is the same dependence trap as in the L1-vs-L2 analysis.
- For both tree models RAW and CLIP give identical AUC on every fold. Winsorising beyond the last split threshold cannot change a tree's partitions.

### 2. Where the RAW loss comes from (Fig. 2)

The whole LR-L2 deficit sits in the **4 of 50 folds** in which *both* outliers fell into the validation fold:

| Outliers in the validation fold | Folds | LR-L2 ΔAUC (RAW − CLEAN) |
|---|---|---|
| 0 (both in training) | 34 | +0.0006 |
| 1 | 12 | +0.0003 |
| 2 (training fold clean) | 4 | **−0.0427** |

- In those 4 folds the model was fitted on clean rows. It learned a coefficient of +0.43 to +0.56 per SD and then scored the two non-failing blocks at P(failure) = 0.995–1.000.
- When even one outlier was in the training fold, the fit pushed the variable's coefficient towards zero (|coef| ≤ 0.093 per SD). The redundant `surface_debris` carries the same signal, so ignoring the variable costs nothing.
- **The damage is an inference-time extrapolation failure, not a fitting failure.** It also explains why the neural net (−0.0033) and LR-L1 (−0.0027) show smaller losses in the same folds, while trees are untouched.

### 3. Interpretation is not insensitive (Fig. 3)

**L2 logistic regression, `material_flexibility` coefficient:**

| | CLEAN | CLIP | RAW |
|---|---|---|---|
| Full-data coefficient (per SD) | +0.434 | +0.199 | −0.026 |
| Per raw unit (SD changes with the errors) | +0.160 | +0.070 | −0.005 |
| Bootstrap sign consistency | 0.94 | 0.88 | 0.52 |
| Sign disagrees with CLEAN on the *same* resample | — | 6 % | **47 %** |

- **The weight migrates instead of disappearing.** `surface_debris` rises from 0.93 to 1.27 (+36 %). RAW's coefficient vector is about as far from CLEAN as DROP's (L2 distance 0.35 vs 0.33 over the 7 shared numeric inputs). The errors effectively delete the variable from the explanation.
- In bootstraps, `surface_debris` is the largest numeric coefficient 65.5 % of the time under RAW, against 37.6 % under CLEAN, where `asset_density` (39.5 %) and `material_flexibility` (13.3 %) share the role.
- **Coefficients not tied to the corrupted variable barely move:** `asset_density` 0.955 → 0.953, season effects within ±0.02.
- **LR-L1 is unaffected at full data.** It already zeroes `material_flexibility` in every condition and keeps the same three inputs (debris, asset density, age).
- **In bootstraps the outliers do matter for L1.** The variable is selected in 54 % of resamples under CLEAN, almost always positive. Under RAW it is selected in only 22 %, with no consistent sign (largest single-sign share 12 %).
- **Its overall selection instability is intrinsic.** Feature-selection Jaccard is 0.62–0.67 in every condition, so it comes from redundancy, not from the outliers.

### 4. The errors *hid* the redundancy (Fig. 4)

| | RAW | CLIP | DROP | CLEAN |
|---|---|---|---|---|
| r(`material_flexibility`, `surface_debris`) | .50 | .92 | — | .97 |
| r(`material_flexibility`, failure) | .30 | .61 | — | .65 |
| PCA: variance on PC1 | 59.0 % | 64.6 % | 64.4 % | 65.4 % |
| Condition number of the input correlation matrix | 105 | 149 | 99 | 338 |

Two cells out of 2,912 make the inputs look *less* redundant. Cleaning more than triples the condition number. The redundancy that protects prediction is real; the errors masked it.

### 5. Synthetic stress test (supplementary; Fig. 5)

This part is **synthetic.** Additional training rows, chosen at random and independently of the label, are set to the observed error value 91.16, at 2 %, 5 %, 10 % and 20 % of rows (5 seeds each), with the same CV protocol.

- **Gradient boosting** stays within 0.965–0.972 in every condition and at every rate.
- **LR-L2 under RAW is non-monotonic:** 0.9604 at the real 0.55 % rate, then 0.9643 at 2 % and 0.9635–0.9639 above. With more corrupted rows, almost every training fold contains errors, so the fit learns to ignore the variable and the extrapolation failure of §2 disappears. *A little corruption hurt more than a lot.*
- **CLEAN keeps AUC flat but does not keep the interpretation.** Median-imputing a growing share of the column weakens it, and its L2 coefficient falls from +0.43 to −0.26 at 20 %.
- The 3×IQR rule would stop detecting a point mass above ~25 % contamination; this was not tested.

## Interpretation

1. **Redundancy buffers prediction.** With an almost-duplicate input (r = .97), a model can drop or down-weight a corrupted feature at almost no cost. Here, 0 of 30 contrasts survive correction and the largest effect is under 0.004 AUC.
2. **It does not buffer explanation.** The same substitution that rescues prediction rewrites the explanation: under RAW the L2 model attributes `material_flexibility`'s signal to `surface_debris`. A reader would conclude the variable is irrelevant (sign flips against CLEAN in 47 % of paired resamples) when, cleaned, it correlates .65 with failure.
3. **Cleaning protects scoring.** The one real predictive risk is a clean-trained model meeting a corrupted value at prediction time. The fold-fitted fence inside the pipeline prevents it; dropping the variable prevents it too, at no measurable AUC cost.

## Limitations

- **Only two real errors, in one variable, both on non-failure blocks.** Errors on failing blocks would be scored "correctly" high by the same extrapolation, so the sign of the harm depends on the labels.
- **Hyper-parameters were tuned under CLEAN** in the main study. This slightly favours CLEAN, though no comparison favours it significantly.
- **The corrected t-test is approximate,** and Holm over 30 tests is conservative. With AUC differences this small, power is low: the study can rule out large effects, not small ones.
- **AUC only.** Calibration was not assessed. RAW's P ≈ 1 predictions on the corrupt rows would hurt log-loss or Brier more visibly.
- **Coefficients are per SD,** and the SD itself changes with the errors (5.12 RAW vs 2.71 CLEAN). Per-unit values are reported to keep comparisons honest.
- **The stress test injects a single point mass at random rows.** Other corruption mechanisms (noise, scaling errors, label-dependent errors) could behave differently.

## Outputs

`results/outlier_cv_results.csv`, `outlier_fold_auc.csv`, `outlier_pairwise_tests.csv` (30 tests: corrected and naive p, Holm, CIs), `outlier_coef_stability.csv`, `outlier_mechanism_folds.csv`, `outlier_stress_test.csv`, `outlier_summary.json`, `outlier_mechanism_summary.json`, `figs_outlier/fig1–fig5` (PDF and PNG).
