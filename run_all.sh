#!/usr/bin/env bash
# Rebuild every result, figure and the poster from data/urbandata.csv.
# Usage: bash run_all.sh [main|outlier|quality|all]   (default: all)
# Runtime on 2 CPU cores: main ~15 min, outlier ~10 min, the rest < 2 min.
set -euo pipefail
cd "$(dirname "$0")"
DATA=data/urbandata.csv
OUT=results
STAGE=${1:-all}
mkdir -p "$OUT/logs"
[ -f "$DATA" ] || { echo "missing $DATA (see data/README.md)"; exit 1; }
py() { echo ">> $*"; python -I "$@" > "$OUT/logs/$(basename "$1" .py).log" 2>&1; }

if [[ $STAGE == all || $STAGE == main ]]; then
  py src/eda.py "$DATA"
  py src/eda2.py "$DATA"
  py src/run_cv.py "$DATA" "$OUT"            # 254 settings x 50 folds, training partition only
  py src/final.py "$DATA" "$OUT"             # selection, OOF threshold, single test evaluation
  py src/extra.py "$DATA" "$OUT"             # 300 re-splits, PCA, minimal models
  py src/l1_vs_l2.py "$DATA" "$OUT"          # paired L1/L2 test, 1000 shared bootstraps
fi
if [[ $STAGE == all || $STAGE == outlier ]]; then
  py experiments/outlier_sensitivity/outlier_sensitivity.py "$DATA" "$OUT"
  py experiments/outlier_sensitivity/outlier_mechanism.py "$DATA" "$OUT"
  py experiments/outlier_sensitivity/outlier_figures.py "$OUT"
  py experiments/outlier_extension/outlier_extension.py "$DATA" "$OUT"
  py experiments/outlier_extension/outlier_ext_figures.py "$OUT"
fi
if [[ $STAGE == all || $STAGE == quality ]]; then
  py experiments/data_quality/data_quality.py "$DATA" "$OUT"
  py experiments/data_quality/imputation_check.py "$DATA" "$OUT"
fi
echo "done: $STAGE"
