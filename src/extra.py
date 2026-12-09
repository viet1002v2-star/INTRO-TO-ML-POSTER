"""Extra insight checks (no model selection happens here; hyper-parameters are fixed).
Usage: python -I extra.py data.csv outdir"""
import sys
import json
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_validate
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
import common as C

warnings.filterwarnings("ignore")
data, out = sys.argv[1], Path(sys.argv[2])
S = json.load(open(out / "summary.json"))
raw = C.load(data)
tr_raw, te_raw = C.split(raw)
fences = C.fit_fences(tr_raw)
tr, _ = C.clean(tr_raw, fences)   # descriptive copy (errors -> NaN)
te, _ = C.clean(te_raw, fences)
X, y = C.clean(tr_raw, {})[0].drop(columns=[C.TARGET]), tr[C.TARGET].values  # model inputs
cv = C.cv_splitter(10)
folds = np.load(out / "cv_fold_auc.npy")
res = pd.read_csv(out / "cv_results.csv")
chosen_id = int(res.index[res.label == S["chosen_label"]][0])
fa = folds[chosen_id]
S["cv_fold_auc_min"], S["cv_fold_auc_max"] = float(fa.min()), float(fa.max())
S["cv_frac_folds_ge_test"] = float((fa >= S["test"]["auc"]).mean())
print("chosen fold AUCs: min %.3f max %.3f; share >= test AUC: %.2f" % (fa.min(), fa.max(), S["cv_frac_folds_ge_test"]))

# 1) how lucky was our test split? 300 alternative stratified 80/20 splits, same pipeline, fixed C=1.
# Each re-split fits its own range-check fence, median imputer and scaler on its own 80 % (v0.6 fix:
# previously the fence came from OUR training partition and was applied to all 456 rows).
clean_all, _ = C.clean(raw, {})
aucs = []
for s in range(300):
    a, b = train_test_split(clean_all, test_size=0.2, stratify=clean_all[C.TARGET], random_state=1000 + s)
    m = C.mk(C.pre(fence=True), C.lr(1.0)).fit(a.drop(columns=[C.TARGET]), a[C.TARGET])
    aucs.append(roc_auc_score(b[C.TARGET], m.predict_proba(b.drop(columns=[C.TARGET]))[:, 1]))
aucs = np.array(aucs)
S["split_auc_median"] = float(np.median(aucs))
S["split_auc_p05"], S["split_auc_p95"] = float(np.percentile(aucs, 5)), float(np.percentile(aucs, 95))
S["split_auc_pct_of_ours"] = float((aucs < S["test"]["auc"]).mean())
print("300 re-splits: median %.3f, 5-95%% [%.3f, %.3f]; our test AUC beats %.0f%% of splits"
      % (S["split_auc_median"], S["split_auc_p05"], S["split_auc_p95"], 100 * S["split_auc_pct_of_ours"]))
print("expected spring failures in test from train rate: %.1f (observed %d)"
      % (20 * tr[tr.inspection_season == "spring"].failure.mean(),
         te[te.inspection_season == "spring"].failure.sum()))

# 2) redundancy: PCA of the 8 numeric inputs (train), minimal models
num_pipe = C._num_pipe(scale=True)
Z = num_pipe.fit_transform(tr[C.NUM])
pca = PCA().fit(Z)
S["pc1_var"] = float(pca.explained_variance_ratio_[0])
print("PC1 explains %.1f%% of numeric variance; loadings:" % (100 * S["pc1_var"]),
      dict(zip(C.NUM, np.round(pca.components_[0], 2))))
mini = {}
for name, num in [("season + surface_debris", ["surface_debris"]),
                  ("season + asset_density", ["asset_density"]),
                  ("season + debris + asset_density", ["surface_debris", "asset_density"])]:
    r = cross_validate(C.mk(C.pre(num=num, fence=True), C.lr(1.0)), X, y, cv=cv, scoring="roc_auc", n_jobs=2)
    mini[name] = (r["test_score"].mean(), r["test_score"].std(ddof=1))
# season + PC1
from sklearn.compose import ColumnTransformer
pc_pre = ColumnTransformer([("num", Pipeline([("fence", C.FenceToNaN((C.NUM.index("material_flexibility"),))),
                                               ("imp", C.SimpleImputer(strategy="median")),
                                               ("sc", C.StandardScaler()), ("pca", PCA(n_components=1))]), C.NUM),
                            ("cat", C._cat_pipe(), C.CAT)])
r = cross_validate(C.mk(pc_pre, C.lr(1.0)), X, y, cv=cv, scoring="roc_auc", n_jobs=2)
mini["season + PC1 of 8 numeric"] = (r["test_score"].mean(), r["test_score"].std(ddof=1))
for k, (m, s) in mini.items():
    print(f"  {k:34s} CV AUC {m:.4f} +- {s:.4f}")
S["minimal_models"] = {k: [float(m), float(s)] for k, (m, s) in mini.items()}

# 3) threshold trade-off on OOF predictions (training data only)
oof = pd.read_csv(out / "train_oof_predictions.csv")
rows = []
for t in [0.2, 0.3, 0.4, S["threshold"], 0.5, 0.6]:
    pr = (oof.p >= t).astype(int)
    tp = ((pr == 1) & (oof.failure == 1)).sum(); fn = ((pr == 0) & (oof.failure == 1)).sum()
    fp = ((pr == 1) & (oof.failure == 0)).sum(); tn = ((pr == 0) & (oof.failure == 0)).sum()
    rows.append(dict(t=round(t, 3), sens=tp / (tp + fn), spec=tn / (tn + fp), prec=tp / (tp + fp),
                     fp_per_100=100 * fp / len(oof), fn_per_100=100 * fn / len(oof)))
tt = pd.DataFrame(rows)
print(tt.round(3).to_string(index=False))
S["threshold_tradeoff"] = tt.to_dict(orient="records")

# 4) simple rule from the depth-2 tree, evaluated on OOF-free training fit (descriptive only)
rule = ((tr.surface_debris > 9.49) | (tr.inspection_season == "summer")).astype(int)
S["rule_train_bacc"] = float(((rule == 1) & (tr.failure == 1)).sum() / tr.failure.sum() / 2 +
                             ((rule == 0) & (tr.failure == 0)).sum() / (tr.failure == 0).sum() / 2)
print("rule 'debris>9.49 or summer' train balanced acc: %.3f" % S["rule_train_bacc"])

# 5) misclassified test rows in detail
tp_ = pd.read_csv(out / "test_predictions.csv")
mis = tp_[tp_.pred != tp_.failure]
print(mis[["inspector_id", "inspection_season", "surface_debris", "asset_density", "recent_precipitation",
           "infrastructure_age", "material_flexibility", "p", "failure"]].round(3).to_string())
S["test_misclassified"] = mis[["inspection_season", "surface_debris", "p", "failure"]].round(3).to_dict(orient="records")
# season-level medians for context
print(tr.groupby("failure")[["surface_debris", "asset_density"]].median())
json.dump(S, open(out / "summary.json", "w"), indent=1, default=float)
print("updated summary.json")
