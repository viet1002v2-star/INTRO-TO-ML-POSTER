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
- **AUC only (in §§1–5).** Calibration was not assessed in the original study. Extension B below now covers it.
- **Coefficients are per SD,** and the SD itself changes with the errors (5.12 RAW vs 2.71 CLEAN). Per-unit values are reported to keep comparisons honest.
- **The stress test injects a single point mass at random rows.** Other corruption mechanisms (noise, scaling errors, label-dependent errors) could behave differently.

## Outputs

`results/outlier_cv_results.csv`, `outlier_fold_auc.csv`, `outlier_pairwise_tests.csv` (30 tests: corrected and naive p, Holm, CIs), `outlier_coef_stability.csv`, `outlier_mechanism_folds.csv`, `outlier_stress_test.csv`, `outlier_summary.json`, `outlier_mechanism_summary.json`, `figs_outlier/fig1–fig5` (PDF and PNG).

---

# Extension: DELETE, calibration, and a redundancy ablation

*Added after the original study. Code: `experiments/outlier_extension/outlier_extension.py` and `experiments/outlier_extension/outlier_ext_figures.py`. Nothing above this line was rerun or changed, except that the "AUC only" limitation now points here. As a consistency check, the extension reproduces the original RAW/CLEAN/CLIP/DROP per-fold AUCs to within 1.1 × 10⁻¹⁶. The held-out test set was not used.*

**What is real and what is synthetic.**
- **A and B use the real data.** These are the training partition, its two real errors, and the same 50 folds as above.
- **C is synthetic.** It injects corruption into a cleaned copy of the data, so its numbers describe what *could* happen under an assumed error mechanism, not what happened in urbandata.

## A. DELETE: removing whole rows (real data; Fig. A)

**Condition.** Inside each training fold, the 3×IQR fence on `material_flexibility` is fitted, and every training row outside it is deleted. Validation rows are never deleted or modified. The models, hyperparameters, seeds and folds are the same as for the other four conditions.

**What DELETE actually does.** The fence removed 2 rows in 34 of the 50 folds and 1 row in 12. In the other 4 folds both errors were already in validation. In the 16 folds where a corrupted row sits in validation, DELETE has trained on clean rows only, so it must extrapolate to 91.16 at scoring time. This is the same failure mechanism as §2, but now it is guaranteed rather than incidental.

**Mean CV metrics, LR-L2.** (All models and metrics are in `outlier_ext_fold_metrics.csv`.)

| | RAW | DELETE | CLEAN | CLIP | DROP |
|---|---|---|---|---|---|
| AUC | .9604 | .9556 | .9633 | .9634 | .9640 |
| Brier | .0670 | .0708 | .0654 | .0653 | .0647 |
| log-loss | .2500 | .2754 | .2350 | .2347 | .2331 |

**Paired tests.** There are 10 condition pairs × 5 models = 50 tests per metric, with Holm correction within each metric.

- **No comparison is significant after correction, for any metric (0 of 150).** The smallest corrected p is .20, so every Holm-adjusted p is 1.0.
- The uncorrected paired t-test would have declared 19, 21 and 15 of the 50 significant for AUC, Brier and log-loss. This is the fold-overlap inflation that the Nadeau–Bengio correction exists to remove.
- **The largest effect is DELETE − CLEAN for LR-L2:** ΔAUC −.0076 (95 % CI −.0213 to .0061, p = .27); ΔBrier +.0053 (CI −.0037 to .0143); Δlog-loss +.040 (CI −.036 to .117).
- **The effect is all in the folds with a corrupted row in validation.** In those 16 folds ΔAUC is −.0239: −.043 in the 4 folds with both errors in validation, and −.018 in the 12 folds with one.
  - In the 4 folds with both errors in validation, the training rows *are* identical (there is nothing to delete or impute). All of the difference comes from how each pipeline treats the validation rows: CLEAN imputes them, DELETE passes 91.16 through.
  - In the other 34 folds both errors are in training, and the training data is *not* the same. DELETE removes the 2 rows; CLEAN keeps them and imputes `material_flexibility`. The two pipelines still give nearly the same validation AUC (mean ΔAUC +.00002, largest single fold |.00084|). Equal AUC here does not mean equal training data.

**Reading.** DELETE is *not* a safer version of CLEAN. Because it removes the only examples of the error value from training, the model has no reason to learn that 91.16 is unreliable. CLEAN, by contrast, has a pipeline step that intercepts the value at scoring time. Pointwise, DELETE is the worst condition for both LR models. The study cannot show that this difference is real (the CIs include 0). It can only show that no condition is detectably better than leaving the errors in.

**What A does and does not isolate.** DELETE and CLEAN differ in two ways: (i) what happens to corrupted *training* rows (removed vs imputed), and (ii) whether a corrupted *validation* row is intercepted at scoring time (DELETE has no such step; CLEAN does). The comparison is between two complete pipelines. The near-zero difference in the 34 folds with no corrupted validation row suggests (i) matters little here, and the loss comes from (ii). But A was not designed to separate them; no DELETE-plus-scoring-fence variant was run.

**Negative result.** Tree models (DT, GB) and NN are flat across all five conditions. For them, DELETE versus CLEAN differs by at most .0011 AUC.

## B. Calibration (real data; Figs. B1, B2)

**Discrimination and calibration are reported separately.**
- AUC measures ranking only.
- Brier and log-loss are proper scoring rules that mix ranking and calibration.
- The calibration slope and intercept (logistic recalibration on logit p) and ECE (10 bins) measure calibration only.

**Handling repeated predictions.** Every row is predicted once per CV repeat, which gives 10 out-of-fold predictions per row. Reliability curves, ECE, slope and intercept are therefore computed **within each repeat** (364 predictions, no row counted twice) and then summarised as mean ± SD across the 10 repeats. Predictions are never pooled across repeats into a single 3,640-point curve.

| LR-L2 | RAW | DELETE | CLEAN | CLIP | DROP |
|---|---|---|---|---|---|
| calibration slope | 0.98 | 0.88 | 1.02 | 1.03 | 1.04 |
| calibration intercept | −0.04 | −0.12 | 0.00 | 0.00 | 0.01 |
| ECE | .033 | .035 | .031 | .032 | .029 |

All other models are in `outlier_ext_calibration.csv` and `outlier_ext_summary.json`.

**Findings.**

1. **The corruption shows up in calibration more than in ranking.** DELETE pulls LR-L2's slope from about 1.0 down to 0.88 (intercept −0.12), meaning the model's predictions become too extreme. For LR-L1 the slope is 0.95. Neither shift is formally tested, and the AUC changes for the same models are small and non-significant (Experiment A).
2. **The two corrupted rows explain this (Fig. B2).** Both rows are true non-failures.
   - Under DELETE, LR-L2 gives them mean P(failure) = .979 (row 87) and .988 (row 235).
   - Those two rows alone contribute 7.7 % and 7.1 % of LR-L2's total out-of-fold log-loss. They are 0.55 % of the rows.
   - Under RAW the mean probabilities are .41 and .48, but in some repeats they reach P = 1.000.
   - Under CLEAN and DROP they are ≤ .064.
   - NN under DELETE gives means of .38 and .30. GB under RAW and CLIP reaches .99 on row 235 in one repeat.
3. **An unexpected result: tree models are badly calibrated regardless of the errors.** DT and GB have a calibration slope of about 0.26–0.27 in *every* condition, including CLEAN.
   - 65 % (DT) and 59 % (GB) of their out-of-fold predictions are exactly 0 or 1.
   - This is why their log-loss (about 0.95 and 0.55) is far above the LR and NN models (about 0.23–0.28).
   - Their absolute log-loss depends heavily on the 10⁻¹⁵ clipping constant used to avoid log(0). Only within-model differences between conditions are meaningful.
   - This overconfidence comes from the model class and its hyperparameters, not from the outliers.

**What not to conclude.** A lower AUC in a condition does not imply worse calibration, and the reverse holds too. GB has the best AUC in this study (.969–.970) and the worst calibration slope. None of the calibration differences between conditions were formally tested. The figures and tables are descriptive.

## C. Redundancy ablation (SYNTHETIC; Figs. C1, C2)

**The question, without assuming the answer.** Does having a near-duplicate of `material_flexibility` (namely `surface_debris`, r = .97) make LR-L2 less sensitive to corrupted `material_flexibility` values?

**Design.**

- **Reference data.** The training partition with its 2 real error rows removed (n = 362), so the only errors are the injected ones.
  - Splits are regenerated with the same scheme (5 × 10, seed 42). They are therefore *not* the same splits as in A and B.
  - All preprocessing is fitted on the training folds.
- **Feature configurations.**
  - F1: all features.
  - F2: `season` + `material_flexibility` (no redundant partner).
  - F3: F2 + `surface_debris`.
- **Corruption.** The rates are 0.55 % (the real rate), 2 %, 5 %, 10 % and 20 %, each with 5 seeds. Corrupted rows are chosen at random, independently of the label, and set to 91.16. The masks are paired across configurations, so F1, F2 and F3 see exactly the same corrupted rows.
- **Scenarios.**
  - Train-only: corrupt training rows, score clean validation rows.
  - Inference-only: train on clean rows, score corrupted validation rows.
  - Both: corrupt training and validation rows.
- **Outcome.** For each fold, the change in AUC, Brier and log-loss relative to that configuration's own uncorrupted baseline on the same fold.
- **Tests.** Difference-in-differences tests compare the F3 change with the F2 change (does adding the redundant predictor help?) and the F1 change with the F3 change (does adding everything else help further?). Each uses a Nadeau–Bengio corrected t-test over the 50 folds (seed-averaged), with Holm correction over the 30 tests per metric.

**Uncorrupted baselines.**

| | AUC | Brier | log-loss | coef(mf) |
|---|---|---|---|---|
| F1 | .9627 | .0660 | .2380 | 0.46 |
| F2 | .9591 | .0748 | .2538 | 2.13 |
| F3 | .9635 | .0692 | .2396 | 0.51 |

### Results

**1. Training-time corruption: redundancy protects prediction.**

- **F2 (no redundant partner).** Corruption costs 0.015 AUC at 0.55 % and 0.040 at 5 %. Brier rises by 0.021–0.056 and log-loss by 0.06–0.16.
- **F3 and F1.** At every rate the AUC change is within ±0.0013 of baseline, and Brier and log-loss do not get worse.
- **Tests, F3 vs F2.**
  - Brier and log-loss: significant after Holm at every rate, in both train-only and both. For train-only log-loss at 5 %, the difference is −0.162 (CI −0.222 to −0.103).
  - AUC: the CIs mostly exclude 0, but only "both" at 20 % survives Holm (p_holm = .046). Every other AUC comparison has p_holm ≥ .10.
  - The AUC protection is therefore real in direction and consistent, but it is weaker evidence than the protection on the probability metrics.
- **F1 vs F3 is never significant, for any metric, scenario or rate.** Once one redundant partner is present, the other six features add no measurable protection.

**2. Inference-time corruption: redundancy does *not* protect ranking.**

- All three configurations lose a lot of AUC. At 20 % the losses are F1 −0.116, F3 −0.124 and F2 −0.160.
- F3 vs F2 is not significant for AUC or Brier at any rate after Holm.
- It is significant only for log-loss, at rates ≥ 2 %. At 20 % the log-loss increase is +0.96 for F3 against +4.19 for F2.
- **Mechanism.** Without corruption in training, the model has no reason to down-weight `material_flexibility`. A value of 91.16 therefore drives the logit regardless of what other features are present. Redundancy reduces how far the probabilities are pushed (smaller coefficient: 0.51 vs 2.13 per SD), but it does not stop corrupted rows being ranked among the failures.

**3. Under training-time corruption, the explanation is rewritten whether or not redundancy is present (Fig. C2).**

- Under train-only corruption the `material_flexibility` coefficient collapses in every configuration.
  - F1: from 0.46 to 0.25× baseline already at 0.55 %, and about 0 from 2 % upward.
  - F3: the same pattern.
  - F2: from 2.13 to about 0.2 (0.1× baseline) from 5 % upward.
- The coefficient is also very unstable: F2 at the real 0.55 % rate gives 1.62 ± 1.03 SD across folds and seeds.
- So under training-time corruption, redundancy changes *what the corruption costs in prediction*, not *whether the explanation survives*. With a redundant partner, the model keeps its predictions by moving the weight onto `surface_debris`. That is the same substitution seen in the real data (§3 above), now reproduced under controlled corruption.

**Unexpected behaviour.**
- **F2's train-only AUC loss is not monotonic in the corruption rate.** It is largest at 5 % (−0.040) and smaller at 20 % (−0.030). This matches the non-monotonicity in §5: with more corrupted rows the fit learns to ignore the variable, while a few corrupted rows mostly cause extreme leverage.
- **For F1 and F3, train-only corruption gives very slightly *lower* Brier and log-loss than baseline** (by about 0.001 and 0.003). This is within fold noise (see the CI bands in Fig. C1) and was not tested against 0. It should not be read as corruption helping.

### Answer to the hypothesis

**The hypothesis is partly supported:**
- *Supported:* adding a redundant predictor reduced sensitivity to **training-time** corruption, clearly for Brier and log-loss, and in direction (with weaker formal evidence) for AUC.
- *Not supported:* it did **not** reduce the loss in ranking from **inference-time** corruption. It only limited how extreme the probabilities became.
- *Not supported:* it did **not** protect the coefficient-based explanation under **training-time** corruption. The `material_flexibility` coefficient collapsed in F1, F2 and F3 alike. (The "both" scenario uses the same training fits, so its coefficients are the same.)
- *Not applicable to inference-only corruption:* there the model is fitted on clean rows, so the coefficients are by construction identical to the baseline. Coefficient stability is not what changes. What changes is each corrupted row's prediction and the contribution of `material_flexibility` to it (coefficient × corrupted standardised value). Feature contributions were not measured row by row, so the report makes no claim about them beyond the metric changes above.

## Extension limitations

- **C is synthetic and uses a single error mechanism.** That mechanism is a point mass at the observed error value, at rows chosen independently of the label. Label-dependent errors, noise or scaling errors could behave differently. The real data has only 2 errors, so C's higher rates are extrapolations, not observations.
- **C uses a different reference sample and different splits from A and B** (n = 362 rather than 364, with regenerated folds). Its baselines are not directly comparable to the A/B numbers.
- **C covers LR-L2 only,** because the explanation question concerns coefficients. Other models were not ablated.
- **Hyperparameters were not re-tuned** for DELETE, for F2 or F3, or under corruption. They are the main study's choices, tuned under CLEAN with all features.
- **Power in A is low.** The study can rule out large effects (LR-L2 CIs about ±0.014 AUC; others narrower), not small ones. "Not significant" here means the study could not detect a difference, not that there is none.
- **Calibration metrics were computed on a single cross-validation design,** and slope and ECE differences were not formally tested.
- **The DT and GB log-loss values depend on the clipping constant;** see B, point 3.

## Extension outputs

- **CSV:**
  - `results/outlier_ext_fold_metrics.csv`: per-fold AUC, Brier and log-loss for 5 models × 5 conditions.
  - `outlier_ext_pairwise_tests.csv`: 150 tests, with corrected and naive p, Holm-adjusted p, CIs, and the effect split by whether the fold has a corrupted row in validation.
  - `outlier_ext_calibration.csv`: per-repeat reliability bins.
  - `outlier_ext_corrupt_rows.csv`
  - `outlier_ext_redundancy.csv`
  - `outlier_ext_redundancy_tests.csv`
- **JSON:** `outlier_ext_summary.json`
- **Arrays:** `outlier_ext_oof.npz` (out-of-fold predictions, 10 repeats × 364 rows)
- **Figures:** `figs_outlier/figA_*`, `figB1_*`, `figB2_*`, `figC1_*`, `figC2_*` (PDF and PNG)

---

# Methodology audit

*Added in v0.5. These changes affect the main coursework pipeline (`src/`), not the outlier experiments.*

**1. The range check moved inside the folds.**
- *Before.* The 3×IQR fence on `material_flexibility` was fitted once on the whole training partition, and the flagged cells were set to missing before cross-validation. Each validation fold's own rows therefore helped set the fence used to clean it.
- *After.* The fence is now a pipeline step (`common.FenceToNaN`) and is re-fitted on every training fold, bootstrap sample and re-split, like the imputer and the scaler.
- *Effect.* All 254 settings × 50 folds were rerun. The fold AUCs are **identical** (largest absolute difference 0), as are the selection, threshold, test metrics, ablations, coefficients and bootstrap intervals. This is consistent with each fold's fence flagging exactly the same two cells. In principle the old approach leaked information; in practice the numbers are unchanged.

**2. The 300 re-splits now fit their own cleaning.**
- *Before.* `extra.py` applied the fence from *our* training partition to all 456 rows before drawing 300 alternative 80/20 splits.
- *After.* Each re-split now fits its fence, imputer and scaler on its own 80 %.
- *Effect.* The median (.974), the 5–95 % range and the result that our test AUC beats 96 % of re-splits are all unchanged.

**3. Exploration is restricted to the training partition.**
- *Before.* `eda.py` and `eda2.py` read all 456 rows, test labels included (for example, χ² tests and single-feature AUCs against `failure`). This conflicted with the "split first" claim.
- *After.* Both scripts now use the training partition only.
- *Effect.* Every decision that came out of exploration survives:
  - The same two `material_flexibility` values are flagged.
  - `inspection_window` and `inspector_id` still show no association with failure. Their χ² p-values on training rows only are .36 and .44, compared with .29 and .77 on all rows.
  - Season is still strongly associated with failure (p ≈ 3 × 10⁻³⁵).
  - The single-feature AUCs keep the same leading group: debris, asset density, precipitation and flexibility at .89–.92.
- *Remaining caveat.* The original exploration *did* see the test labels. Every later choice matches what the training rows alone support, but the exploration itself cannot be undone.

**4. Other fence hits are deliberate.** On the training partition the 3×IQR rule also flags:
- 3 values of `structural_mass_ratio` (14.32–14.82, against a fence of 14.28). These sit just past the fence and continue the upper tail.
- 27 values of `moisture_stress`, a skewed variable with 28 distinct values.

Only `material_flexibility` is range-checked, because only its flagged values are isolated, impossible-looking and contradicted by a redundant partner.

---

# Data quality: what are the two 91.16 values?

*Added in v0.6. Code: `experiments/data_quality/data_quality.py` and `imputation_check.py`. Training partition only; no model choice depends on this section.*

Everywhere in this report, "error" means **suspected gross error**. The data cannot show how the value was produced.

**Evidence that the values are not genuine extremes** (Fig. `figs_quality/fig_data_quality`):

| Check | Result |
|---|---|
| Fence | Both values (91.16) lie far above the training 3×IQR fence [20.7, 43.7]. The other 362 values span 24.9–40.5. |
| Redundant partner | Among the in-fence rows, `material_flexibility` ≈ 1.27 + 3.35 × `surface_debris` (r = .971, residual SD 0.645). The two rows have debris values of 8.96 and 9.19, so the fit implies 31.3 and 32.1. Their standardised residuals are **92.8 and 91.6**. The largest residual among the 362 in-fence rows is 4.5. |
| Other fields | Every other numeric field of both rows lies between the 8th and 66th percentile of the training partition. Both rows are winter inspections and both are non-failures. They were recorded by different inspectors (2 and 5) in different time windows. |
| Scale error? | Observed/implied ratios are 2.91 and 2.84. Both rows hold the identical value while their implied values differ, so no single multiplicative factor fits both. |

**A negative result, which corrects an earlier claim.** The two values are identical to full stored precision (91.1579130126406). This looked like evidence for a placeholder, but it is not. Exact repeats are common in this column. Among the in-fence rows, 38 values occur more than once, covering 22 % of those rows. These are pairs of otherwise different rows, often with similar debris values. The duplicate therefore carries no diagnostic weight, and the conclusion rests on the cross-feature residual alone.

**Conclusion.** The two values are almost certainly not real measurements. What produced them (an entry error, a placeholder or a processing fault) cannot be determined without the data source. This stays a limitation and is not something further analysis can resolve.

**Does the choice of imputation matter?** As a small check, two pipelines were compared on the same 50 folds and the same five models:
- median imputation (the main study's choice);
- regression imputation from `surface_debris`, fitted on each training fold's in-fence rows.

The two strategies fill almost the same values: 31.3 and 32.1 by regression against a median of 31.9. Accordingly:
- The largest absolute AUC difference is 0.0002 (GB). For LR-L1, all 50 folds are identical; for LR-L2, 48 of 50 are.
- After Holm correction, 0 of the 15 tests (5 models × AUC, Brier, log-loss) are significant.
- The median pipeline reproduces the CLEAN numbers above exactly (LR-L2 .9633, GB .9700).

This closes the question. With only two affected rows, both sitting at mid-range debris, the imputation strategy has no measurable effect here. Regression imputation would matter more if the errors had occurred at extreme debris values.

---

# Reproducibility audit

*Added in v0.7. Code: `run_all.sh`; the package versions are pinned in `requirements.txt`.*

**What was run.** A fresh checkout of v0.7 plus `data/urbandata.csv` (MD5 `db30389c…`), with `bash run_all.sh all` and no cached files. On 2 CPU cores this took 12.6 min: main pipeline 6 min, outlier experiments 6.5 min, data quality 10 s. Every file in `results/` was then compared with the committed version.

**Exactly reproduced.** These files were bit-identical, or numerically identical where only a timing column differs:
- **The whole coursework pipeline:** all 254 × 50 fold AUCs, the selection, threshold, test metrics and confusion matrix, the 1000-bootstrap coefficient intervals, the ablations, permutation importances, the 300 re-splits, PCA and the season tables.
- Every LR-L2, decision tree, MLP and gradient-boosting result in the outlier study, the extension and the imputation check.
- The whole redundancy ablation (Experiment C) and the data-quality audit.
- All poster numbers: `poster/check_numbers.py` passes on the fresh results.

**Not exactly reproduced: L1 logistic regression.** Every difference traces to LR-L1. It uses the `saga` solver, which shuffles the data and was given no `random_state`, and with redundant inputs its optimum is flat.
- The largest differences are 0.036 in a full-data L1 coefficient (`season=winter`), ≤ 3 × 10⁻⁵ in fold metrics and ≤ 3 × 10⁻⁴ in out-of-fold probabilities.
- p-values for near-zero L1 effects move by up to 0.02.
- No number quoted on the poster changes at its printed precision.
- The L1 numbers in this report should be read as ±1 in the last printed digit.

**Not fixed.** Setting `random_state` in `common.lr(l1=True)` would make L1 deterministic. It would also change every L1 output relative to the committed v0.1–v0.6 results, which were all produced unseeded. It is listed as a one-line follow-up and not applied here.

**Figures.** The PDF bytes differ because of embedded timestamps. PNGs match, except those that plot L1 results.

The full file-by-file comparison is in `results/reproducibility_check.csv`.
