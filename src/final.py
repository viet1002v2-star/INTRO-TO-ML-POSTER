"""Final model selection, test evaluation and insight analyses.
Usage: python -I final.py data.csv outdir"""
import sys
import json
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.model_selection import cross_validate
from sklearn.metrics import (roc_auc_score, confusion_matrix, accuracy_score, balanced_accuracy_score,
                             precision_score, recall_score, f1_score, matthews_corrcoef, brier_score_loss,
                             roc_curve)
from sklearn.inspection import permutation_importance
from sklearn.tree import DecisionTreeClassifier, export_text
import common as C

warnings.filterwarnings("ignore")
data, out = sys.argv[1], Path(sys.argv[2])
S = {}  # summary numbers for the poster

# ------------------------------------------------------------------ data
raw = C.load(data)
tr_raw, te_raw = C.split(raw)
fences = C.fit_fences(tr_raw)          # descriptive statistics only (poster numbers)
tr, fl_tr = C.clean(tr_raw, fences)    # descriptive copy: errors -> NaN
te, fl_te = C.clean(te_raw, fences)
# model inputs: typo map only; the range check is a pipeline step re-fitted on every training set
X, y = C.clean(tr_raw, {})[0].drop(columns=[C.TARGET]), tr[C.TARGET].values
Xte, yte = C.clean(te_raw, {})[0].drop(columns=[C.TARGET]), te[C.TARGET].values
S["n_total"], S["n_train"], S["n_test"] = len(raw), len(tr), len(te)
S["pos_total"], S["pos_train"], S["pos_test"] = int(raw.failure.sum()), int(y.sum()), int(yte.sum())
S["fence_hi"] = fences["material_flexibility"][1]
S["flagged_train"] = len(fl_tr["material_flexibility"])
S["flagged_test"] = len(fl_te["material_flexibility"])
S["flag_value"] = float(tr_raw.loc[fl_tr["material_flexibility"], "material_flexibility"].iloc[0])
mf_ok = tr["material_flexibility"].dropna()
S["mf_min"], S["mf_max_clean"], S["mf_median_train"] = mf_ok.min(), mf_ok.max(), mf_ok.median()
S["mf_sd_clean"] = mf_ok.std()
S["missing_cells_total"] = int(raw.drop(columns=[C.TARGET]).isna().sum().sum())
S["missing_by_col"] = {k: int(v) for k, v in raw.isna().sum().items() if v > 0}

# ------------------------------------------------------------------ CV results -> choose
res = pd.read_csv(out / "cv_results.csv")
folds = np.load(out / "cv_fold_auc.npy")
res["auc_se"] = res["auc_sd"] / np.sqrt(res["n_fits"])
best_per_family = res.sort_values("auc_mean", ascending=False).groupby("family").head(1)
print(best_per_family[["family", "label", "auc_mean", "auc_sd", "auc_se"]].to_string(index=False))
top = res.loc[res.auc_mean.idxmax()]
print("\noverall best:", top.label, round(top.auc_mean, 4))

# corrected resampled t-test (Nadeau & Bengio 2003) between best of each family and overall best
n_tr = len(X)
n_te_fold = n_tr / 5
def nb_ttest(a, b):
    d = a - b
    k = len(d)
    var = d.var(ddof=1)
    t = d.mean() / np.sqrt((1 / k + n_te_fold / (n_tr - n_te_fold)) * var)
    p = 2 * stats.t.sf(abs(t), df=k - 1)
    return d.mean(), t, p
comp = []
for _, r in best_per_family.iterrows():
    dm, t, p = nb_ttest(folds[int(r.id)], folds[int(top.id)])
    comp.append(dict(family=r.family, label=r.label, auc=r.auc_mean, diff_vs_best=dm, p_corrected=p))
comp = pd.DataFrame(comp)
print("\nvs overall best (corrected resampled t-test):\n", comp.round(4).to_string(index=False))
comp.to_csv(out / "family_comparison.csv", index=False)

# selection: most interpretable family whose best is not significantly worse than the top (p > .05)
# and within 1 SE of the top mean
ORDER = ["LogReg-L2", "LogReg-L1", "DecisionTree", "SplineLR", "NaiveBayes", "kNN",
         "SVM-RBF", "NeuralNet", "RandomForest", "GradBoost"]
chosen = None
for fam in ORDER:  # most interpretable family statistically tied with the top setting
    r = comp[comp.family == fam]
    if len(r) and (r.iloc[0].label == top.label or r.iloc[0].p_corrected > 0.05):
        chosen = res.loc[res.label == r.iloc[0].label].iloc[0]
        break
if chosen is None:
    chosen = top
S["n_configs"] = int(len(res))
S["n_fits_total"] = int(res.n_fits.sum())
S["comparison"] = comp.to_dict(orient="records")
print("\nCHOSEN:", chosen.label, round(chosen.auc_mean, 4))
E = {e["label"]: e for e in C.experiments()}
final_pipe = clone(E[chosen.label]["pipe"])
S["chosen_label"] = chosen.label
S["chosen_family"] = chosen.family
S["chosen_params"] = json.loads(chosen.params)
S["chosen_cv_auc"], S["chosen_cv_sd"] = chosen.auc_mean, chosen.auc_sd
S["top_label"], S["top_cv_auc"], S["top_cv_sd"] = top.label, top.auc_mean, top.auc_sd

# ------------------------------------------------------------------ OOF predictions -> threshold
cv = C.cv_splitter(10)
n_rep = 10
oof = np.full((n_rep, n_tr), np.nan)
for i, (a, b) in enumerate(cv.split(X, y)):
    m = clone(final_pipe).fit(X.iloc[a], y[a])
    oof[i // 5, b] = m.predict_proba(X.iloc[b])[:, 1]
oof_p = oof.mean(axis=0)
fpr, tpr, thr = roc_curve(y, oof_p)
j = tpr - fpr
t_youden = float(thr[np.argmax(j)])
S["oof_auc"] = roc_auc_score(y, oof_p)
S["threshold"] = t_youden
print("OOF AUC", round(S["oof_auc"], 4), "Youden threshold", round(t_youden, 3))
for t in [0.5, t_youden]:
    pr = (oof_p >= t).astype(int)
    print(f"  OOF @ {t:.3f}: sens {recall_score(y, pr):.3f} spec {recall_score(y, pr, pos_label=0):.3f}"
          f" prec {precision_score(y, pr):.3f} bacc {balanced_accuracy_score(y, pr):.3f}")

# ------------------------------------------------------------------ final fit on ALL training rows
final = clone(final_pipe).fit(X, y)
p_te = final.predict_proba(Xte)[:, 1]
def metrics(y_, p_, t):
    pr = (p_ >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_, pr, labels=[0, 1]).ravel()
    return dict(auc=roc_auc_score(y_, p_), acc=accuracy_score(y_, pr), bacc=balanced_accuracy_score(y_, pr),
                sens=recall_score(y_, pr), spec=recall_score(y_, pr, pos_label=0),
                prec=precision_score(y_, pr, zero_division=0), f1=f1_score(y_, pr), mcc=matthews_corrcoef(y_, pr),
                brier=brier_score_loss(y_, p_), tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))
S["test"] = metrics(yte, p_te, t_youden)
S["test_at_05"] = metrics(yte, p_te, 0.5)
rng = np.random.default_rng(C.SEED)
boot = []
pos, neg = np.where(yte == 1)[0], np.where(yte == 0)[0]
for _ in range(5000):
    idx = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
    boot.append(roc_auc_score(yte[idx], p_te[idx]))
S["test_auc_ci"] = [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]
print("\nTEST @ Youden:", {k: round(v, 3) for k, v in S["test"].items()}, "AUC CI", np.round(S["test_auc_ci"], 3))
print("TEST @ 0.5   :", {k: round(v, 3) for k, v in S["test_at_05"].items()})
S["majority_acc_test"] = float(1 - yte.mean())

# misclassified test rows
te_out = te.assign(p=p_te, pred=(p_te >= t_youden).astype(int))
print("\nmisclassified test rows:\n", te_out[te_out.pred != te_out.failure][
    ["inspection_season", "surface_debris", "recent_precipitation", "infrastructure_age", "p", "failure"]].round(3))

# ------------------------------------------------------------------ insights
# (a) LR coefficients with bootstrap CIs (only meaningful if final is LR)
feat_names = list(final.named_steps["pre"].get_feature_names_out())
S["feature_names"] = feat_names
if chosen.family.startswith("LogReg"):
    coef = final.named_steps["clf"].coef_.ravel()
    bc = []
    rs = np.random.default_rng(1)
    for _ in range(1000):
        idx = rs.integers(0, n_tr, n_tr)
        m = clone(final_pipe).fit(X.iloc[idx], y[idx])
        bc.append(m.named_steps["clf"].coef_.ravel())
    bc = np.array(bc)
    coef_df = pd.DataFrame(dict(feature=feat_names, coef=coef, lo=np.percentile(bc, 2.5, axis=0),
                                hi=np.percentile(bc, 97.5, axis=0)))
    coef_df["odds_ratio"] = np.exp(coef_df.coef)
    coef_df["sign_stable"] = (coef_df.lo > 0) | (coef_df.hi < 0)
    print("\nLR coefficients (per SD for numeric):\n", coef_df.round(3).to_string(index=False))
    coef_df.to_csv(out / "lr_coefficients.csv", index=False)
    S["intercept"] = float(final.named_steps["clf"].intercept_[0])

# (b) drop-column / ablation dAUC (same CV splits, refit each time)
Cbest = S["chosen_params"].get("C", 1.0)
abl = []
base_folds = None
for name, pipe in C.ablations(Cbest):
    r = cross_validate(pipe, X, y, cv=cv, scoring="roc_auc", n_jobs=2)
    s = r["test_score"]
    if base_folds is None:
        base_folds = s
    dm, t, p = nb_ttest(s, base_folds) if name != "all used features (8 num + season)" else (0, 0, 1)
    abl.append(dict(setting=name, auc=s.mean(), sd=s.std(ddof=1), delta=s.mean() - base_folds.mean(), p=p))
abl = pd.DataFrame(abl)
print("\nablations (LR, C=%s):\n" % Cbest, abl.round(4).to_string(index=False))
abl.to_csv(out / "ablations.csv", index=False)

# (c) permutation importance on TEST (AUC), single columns
pi = permutation_importance(final, Xte, yte, scoring="roc_auc", n_repeats=200, random_state=C.SEED,
                            n_jobs=2)
pi_df = pd.DataFrame(dict(feature=Xte.columns, mean=pi.importances_mean, sd=pi.importances_std))
pi_df = pi_df[pi_df.feature.isin(C.NUM + C.CAT)].sort_values("mean", ascending=False)
print("\npermutation importance on test (dAUC):\n", pi_df.round(4).to_string(index=False))
pi_df.to_csv(out / "perm_importance_test.csv", index=False)

# (d) group behaviour: season (OOF on train, and test)
def group_table(frame, ycol, pcol, t, g):
    rows = []
    for k, d in frame.groupby(g):
        pr = (d[pcol] >= t).astype(int)
        yy = d[ycol].values
        rows.append(dict(group=k, n=len(d), base_rate=yy.mean(), pred_rate=pr.mean(),
                         sens=(pr[yy == 1].mean() if (yy == 1).any() else np.nan),
                         fpr=(pr[yy == 0].mean() if (yy == 0).any() else np.nan),
                         n_pos=int(yy.sum()), fn=int(((pr == 0) & (yy == 1)).sum()),
                         fp=int(((pr == 1) & (yy == 0)).sum()),
                         err=(pr != yy).mean()))
    return pd.DataFrame(rows)
tr_out = tr.assign(p=oof_p)
season_oof = group_table(tr_out, "failure", "p", t_youden, "inspection_season")
season_te = group_table(te_out, "failure", "p", t_youden, "inspection_season")
print("\nby season (OOF train):\n", season_oof.round(3).to_string(index=False))
print("\nby season (test):\n", season_te.round(3).to_string(index=False))
season_oof.to_csv(out / "season_oof.csv", index=False)
season_te.to_csv(out / "season_test.csv", index=False)

# what does the model predict for an identical 'median' block in each season?
med = X.iloc[[0]].copy()
for c in C.NUM:
    med[c] = tr[c].median()  # median of the cleaned training values
season_p = {}
for s in ["winter", "spring", "autumn", "summer"]:
    med["inspection_season"] = s
    season_p[s] = float(final.predict_proba(med)[0, 1])
print("\nP(failure) for the median block by season:", {k: round(v, 3) for k, v in season_p.items()})
S["median_block_p"] = season_p

# block properties by season (selection effect?)
props = tr.groupby("inspection_season")[["infrastructure_age", "surface_debris", "recent_precipitation"]].mean()
print("\nmeans by season (train):\n", props.round(2))
S["age_by_season"] = props["infrastructure_age"].round(1).to_dict()
S["debris_by_season"] = props["surface_debris"].round(2).to_dict()
kw = stats.kruskal(*[g.dropna().values for _, g in tr.groupby("inspection_season")["infrastructure_age"]])
S["age_season_kw_p"] = float(kw.pvalue)

# (e) inspector: are OOF errors concentrated on any inspector?
tr_out["err"] = ((tr_out.p >= t_youden).astype(int) != tr_out.failure).astype(int)
ct = pd.crosstab(tr_out.inspector_id, tr_out.err)
chi2, p_insp, dof, _ = stats.chi2_contingency(ct)
err_rate = tr_out.groupby("inspector_id")["err"].mean()
print("\nOOF error rate by inspector:\n", err_rate.round(3).to_dict(), " chi2 p =", round(p_insp, 3))
S["inspector_err_p"] = float(p_insp)
S["inspector_err_range"] = [float(err_rate.min()), float(err_rate.max())]
S["oof_err_overall"] = float(tr_out.err.mean())
# window
ct = pd.crosstab(tr_out.inspection_window, tr_out.err)
S["window_err_p"] = float(stats.chi2_contingency(ct)[1])
# raw label association tests on TRAIN
for c in ["inspection_window", "inspector_id", "inspection_season"]:
    S[f"chi2_p_{c}"] = float(stats.chi2_contingency(pd.crosstab(tr[c], tr.failure))[1])
print({k: v for k, v in S.items() if k.startswith("chi2")}, "window err p", S["window_err_p"])

# (f) a small tree for human-readable rules
pt = C.mk(C.pre(scale=False, fence=True), DecisionTreeClassifier(max_depth=2, min_samples_leaf=10, random_state=C.SEED)).fit(X, y)
names = list(pt.named_steps["pre"].get_feature_names_out())
print("\ndepth-2 tree rules:\n", export_text(pt.named_steps["clf"], feature_names=names, show_weights=True))

# correlations (train)
corr = tr[C.NUM].corr()
S["max_corr"] = float(corr.where(~np.eye(len(corr), dtype=bool)).abs().max().max())
S["corr_precip_density"] = float(corr.loc["recent_precipitation", "asset_density"])
S["corr_age_debris"] = float(corr.loc["infrastructure_age", "surface_debris"])
S["corr_precip_mass"] = float(corr.loc["recent_precipitation", "structural_mass_ratio"])

json.dump(S, open(out / "summary.json", "w"), indent=1, default=float)
te_out.to_csv(out / "test_predictions.csv", index=False)
tr_out.to_csv(out / "train_oof_predictions.csv", index=False)
print("\nsaved summary.json")
