"""Mechanism check for the outlier study: where were the two outliers in each CV fold, and what
did the fitted RAW L2 model predict for them? Usage: python -I outlier_mechanism.py data.csv outdir"""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import numpy as np, pandas as pd
from sklearn.base import clone
import common as C
data, out = sys.argv[1], Path(sys.argv[2])
# re-declare the condition handler/model factory without re-running the study
src = (Path(__file__).resolve().parent / "outlier_sensitivity.py").read_text()
head = src.split("MODELS = [")[0]
ns = {"__name__": "defs", "__file__": str(Path(__file__).resolve().parent / "outlier_sensitivity.py")}
exec(compile(head.replace("figdir.mkdir(parents=True, exist_ok=True)", ""), "defs", "exec"), ns)
raw = C.load(data); tr_raw, _ = C.split(raw); tr, _ = C.clean(tr_raw, fences={})
X, y = tr.drop(columns=[C.TARGET]), tr[C.TARGET].values
pos = np.where(X["material_flexibility"].values > 60)[0]
splits = list(C.cv_splitter(10).split(X, y))
fa = pd.read_csv(out / "outlier_fold_auc.csv")
rows = []
for i, (a, b) in enumerate(splits):
    n_val = int(np.isin(pos, b).sum())
    rec = dict(fold=i, outliers_in_val=n_val, outliers_in_train=2 - n_val)
    for m in ("LR-L2", "LR-L1", "NN", "GB"):
        rec[f"d_{m}"] = fa[f"{m}|RAW"][i] - fa[f"{m}|CLEAN"][i]
    if n_val:
        p = clone(ns["model"]("LR-L2", "RAW")).fit(X.iloc[a], y[a])
        vv = pos[np.isin(pos, b)]
        rec["p_fail_outlier_rows"] = [round(float(v), 3) for v in p.predict_proba(X.iloc[vv])[:, 1]]
        rec["true_label_outlier_rows"] = y[vv].tolist()
        w = dict(zip([f.split("__", 1)[1] for f in p.named_steps["pre"].get_feature_names_out()], p.named_steps["clf"].coef_.ravel()))
        rec["coef_mf"] = round(w["material_flexibility"], 3)
    rows.append(rec)
M = pd.DataFrame(rows)
M.to_csv(out / "outlier_mechanism_folds.csv", index=False)
g = M.groupby("outliers_in_val")[[c for c in M.columns if c.startswith("d_")]].agg(["mean", "count"]).round(4)
print(g)
print(M[M.outliers_in_val > 0][["fold", "outliers_in_val", "coef_mf", "p_fail_outlier_rows", "true_label_outlier_rows", "d_LR-L2"]].to_string(index=False))
json.dump({"by_outliers_in_val": {int(k): {m: float(M[M.outliers_in_val == k][f"d_{m}"].mean()) for m in ("LR-L2", "LR-L1", "NN", "GB")} | {"n_folds": int((M.outliers_in_val == k).sum())} for k in sorted(M.outliers_in_val.unique())}},
          open(out / "outlier_mechanism_summary.json", "w"), indent=1)
