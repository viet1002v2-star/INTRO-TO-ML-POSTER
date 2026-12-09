# urbandata: predicting localised infrastructure failure

Coursework (CSCU9M5) plus a supplementary study. The coursework question: which classifier best
predicts localised infrastructure failure on `urbandata.csv` (456 city blocks), evaluated with a
held-out test set that is used exactly once.

| | |
|---|---|
| Final model | L2 logistic regression, C = 1 (most interpretable setting not significantly worse than the best of 254) |
| Mean CV AUC | .963 (50 folds, training partition) |
| Test | AUC .996; 32 of 34 failures caught, 1 false alarm (threshold .46) |
| Main caveat | the test split is optimistic: median AUC over 300 re-splits is .974 |

## Layout

```
src/                      coursework pipeline
  common.py               loading, split, typo map, fold-fitted range check (FenceToNaN), model grid
  eda.py, eda2.py         exploration (training partition only)
  run_cv.py               254 settings x 5-fold x 10 repeats on the training partition
  final.py                selection, out-of-fold threshold, refit, single test evaluation, insights
  extra.py                300 re-splits, PCA, minimal models, threshold trade-off
  l1_vs_l2.py             paired L1/L2 test and 1000 shared bootstraps
experiments/              supplementary study (training partition only; test set never used)
  outlier_sensitivity/    RAW / CLEAN / DROP / CLIP, interpretability, synthetic stress test, mechanism
  outlier_extension/      DELETE, calibration, controlled redundancy ablation (synthetic)
  data_quality/           what the two 91.16 values are; median vs regression imputation
results/                  every CSV / JSON / figure the scripts write
reports/supplementary_study.md
poster/                   poster source, generators, number checks, compiled PDF
run_all.sh                rebuild everything from data/urbandata.csv
```

## Reproduce

```
pip install -r requirements.txt
cp /path/to/urbandata.csv data/        # not redistributed, see data/README.md
bash run_all.sh                        # or: main | outlier | quality | poster
```

About 6 minutes for `main` and 6.5 for `outlier` on 2 CPU cores. Every number is reproducible
exactly except those involving L1 logistic regression; see the reproducibility section of
`reports/supplementary_study.md`.

## Provenance

- v0.1 to v0.4 were developed before this repository existed. They were imported afterwards
  from saved snapshots, so their commit dates are import dates, not development dates.
  Apart from path changes for this layout, their code and outputs are unchanged.
- `experiments/` and `reports/` go beyond the coursework brief and are not part of the
  assessed submission.
- Parts of the code and analysis were developed with the help of an AI assistant (Claude, Anthropic).
