# urbandata: predicting localised infrastructure failure

Coursework pipeline (CSCU9M5): train and compare classifiers on `urbandata.csv` with a held-out
test set, repeated stratified cross-validation for model selection, and one final test evaluation.

```
python -I src/run_cv.py  data/urbandata.csv results   # 254 settings x 50 CV folds (training partition)
python -I src/final.py   data/urbandata.csv results   # selection, threshold, single test evaluation
python -I src/extra.py   data/urbandata.csv results   # re-splits, PCA, minimal models
```

The data file is not included; see `data/README.md`.
