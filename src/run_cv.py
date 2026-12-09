"""Run every experiment config with repeated stratified 5-fold CV on the TRAINING partition only.
Usage: python -I run_cv.py data.csv outdir [n_repeats]"""
import sys
import json
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from sklearn.model_selection import cross_validate
import common as C

warnings.filterwarnings("ignore")
data, out = sys.argv[1], Path(sys.argv[2])
n_rep = int(sys.argv[3]) if len(sys.argv) > 3 else 10
out.mkdir(parents=True, exist_ok=True)

df = C.load(data)
tr, te = C.split(df)
fences = C.fit_fences(tr)
tr, flagged_tr = C.clean(tr, fences)
te, flagged_te = C.clean(te, fences)
X, y = tr.drop(columns=[C.TARGET]), tr[C.TARGET].values
cv = C.cv_splitter(n_rep)
scoring = {"auc": "roc_auc", "acc": "accuracy", "bacc": "balanced_accuracy", "f1": "f1"}

rows, fold_auc = [], []
E = C.experiments()
cache = {}
if (out / "cv_results.csv").exists():
    old = pd.read_csv(out / "cv_results.csv")
    old_f = np.load(out / "cv_fold_auc.npy")
    for j, rr in old.iterrows():
        cache[rr["label"]] = (rr.to_dict(), old_f[j])
    print("cached configs:", len(cache))
t0 = time.time()
for i, e in enumerate(E):
    if e["label"] in cache:
        row, fa = cache[e["label"]]
        row = dict(row); row["id"] = i
        rows.append(row); fold_auc.append(fa)
        continue
    t = time.time()
    r = cross_validate(e["pipe"], X, y, cv=cv, scoring=scoring, n_jobs=2, error_score="raise")
    row = dict(id=i, family=e["family"], sweep=e["sweep"], label=e["label"],
               params=json.dumps(e["params"]), n_fits=len(r["test_auc"]))
    for k in scoring:
        row[f"{k}_mean"] = r[f"test_{k}"].mean()
        row[f"{k}_sd"] = r[f"test_{k}"].std(ddof=1)
    row["sec"] = time.time() - t
    rows.append(row)
    fold_auc.append(r["test_auc"])
    if True:
        print(f"[{i+1}/{len(E)}] {e['label'][:70]:70s} AUC {row['auc_mean']:.4f}  {row['sec']:.1f}s"
              f"  (elapsed {time.time()-t0:.0f}s)", flush=True)

res = pd.DataFrame(rows)
res.to_csv(out / "cv_results.csv", index=False)
np.save(out / "cv_fold_auc.npy", np.array(fold_auc))
print("done in", round(time.time() - t0), "s")
print(res.sort_values("auc_mean", ascending=False).groupby("family").head(1)
      [["family", "label", "auc_mean", "auc_sd", "bacc_mean", "f1_mean"]].to_string(index=False))
