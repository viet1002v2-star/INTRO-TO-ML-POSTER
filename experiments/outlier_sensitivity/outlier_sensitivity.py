"""Outlier sensitivity study for material_flexibility (training partition only; test set never touched).

Conditions (all outlier handling is FITTED INSIDE EACH TRAINING FOLD / BOOTSTRAP SAMPLE):
  RAW   keep the two 91.16 entry errors as they are
  CLEAN 3xIQR fences learned on the training fold; values outside -> NaN -> median imputation
  DROP  remove material_flexibility entirely
  CLIP  same fences, but winsorise values to the fence instead of imputing

Models use the hyper-parameters selected in the main study. Same 5-fold x 10-repeat splits
(seed 42) and same model seeds for every condition, so all comparisons are paired.

Part A  CV study: mean/SD AUC, paired differences, Nadeau-Bengio corrected CIs and p, Holm.
Part B  Interpretability (L1, L2): 1000 bootstrap samples shared across conditions/models.
Part C  Correlation structure and PCA per condition (training partition, fences from it).
Part D  SUPPLEMENTARY SYNTHETIC STRESS TEST: extra rows corrupted with the observed error value.

Usage: python -I outlier_sensitivity.py data.csv outdir
Writes: outlier_cv_results.csv, outlier_pairwise_tests.csv, outlier_coef_stability.csv,
        outlier_summary.json, outlier_fold_auc.csv, outlier_stress_test.csv, figs_outlier/*.pdf|png
"""
import sys
import json
import time
import warnings
from itertools import combinations
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import numpy as np
import pandas as pd
from scipy import stats
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_validate
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
import common as C

warnings.filterwarnings("ignore")
data, out = sys.argv[1], Path(sys.argv[2])
figdir = out / "figs_outlier"
figdir.mkdir(parents=True, exist_ok=True)
MF = "material_flexibility"
CONDS = ["RAW", "CLEAN", "DROP", "CLIP"]
EPS = 1e-8


class MFHandler(BaseEstimator, TransformerMixin):
    """Outlier handling for material_flexibility; fences are learned in fit() on training rows only."""

    def __init__(self, mode="RAW", k=3.0):
        self.mode, self.k = mode, k

    def fit(self, X, y=None):
        q1, q3 = X[MF].quantile([0.25, 0.75])
        self.lo_, self.hi_ = q1 - self.k * (q3 - q1), q3 + self.k * (q3 - q1)
        return self

    def transform(self, X):
        X = X.copy()
        if self.mode == "CLEAN":
            X.loc[(X[MF] < self.lo_) | (X[MF] > self.hi_), MF] = np.nan
        elif self.mode == "CLIP":
            X[MF] = X[MF].clip(self.lo_, self.hi_)
        elif self.mode == "DROP":
            X = X.drop(columns=[MF])
        return X


def num_cols(cond):
    return [c for c in C.NUM if not (cond == "DROP" and c == MF)]


def model(name, cond):
    scaled = name in ("LR-L1", "LR-L2", "NN")
    pre = C.pre(num=num_cols(cond), scale=scaled)
    est = {"LR-L1": C.lr(1.0, l1=True), "LR-L2": C.lr(1.0),
           "DT": DecisionTreeClassifier(criterion="gini", max_depth=5, min_samples_leaf=10, random_state=C.SEED),
           "NN": MLPClassifier(hidden_layer_sizes=(2,), activation="tanh", alpha=1.0, solver="lbfgs",
                               max_iter=3000, random_state=C.SEED),
           "GB": HistGradientBoostingClassifier(learning_rate=0.3, max_depth=3, max_iter=300,
                                                early_stopping=False, random_state=C.SEED)}[name]
    return Pipeline([("mf", MFHandler(cond)), ("pre", pre), ("clf", est)])


MODELS = ["LR-L1", "LR-L2", "DT", "NN", "GB"]
t0 = time.time()

# ------------------------------------------------------------------ data: typo fixes only, NO outlier flagging
raw = C.load(data)
tr_raw, _te_untouched = C.split(raw)
tr, _ = C.clean(tr_raw, fences={})          # categorical typo map only; outliers kept
X, y = tr.drop(columns=[C.TARGET]), tr[C.TARGET].values
n = len(y)
out_pos = np.where(X[MF].values > 60)[0]
assert len(out_pos) == 2, out_pos
cv = C.cv_splitter(10)
splits = list(cv.split(X, y))
n_tr_fold = np.mean([len(a) for a, _ in splits]); n_va_fold = np.mean([len(b) for _, b in splits])
rho = n_va_fold / n_tr_fold
outlier_in_val = np.array([np.isin(out_pos, b).any() for _, b in splits])

# ------------------------------------------------------------------ Part A: CV
fold_auc = {}
rows = []
for m in MODELS:
    for c in CONDS:
        r = cross_validate(model(m, c), X, y, cv=splits, scoring="roc_auc", n_jobs=2, error_score="raise")
        s = r["test_score"]
        fold_auc[(m, c)] = s
        rows.append(dict(model=m, condition=c, auc_mean=s.mean(), auc_sd=s.std(ddof=1), n_folds=len(s),
                         auc_mean_outlier_val_folds=s[outlier_in_val].mean(),
                         auc_mean_other_folds=s[~outlier_in_val].mean()))
    print(f"  CV {m} done ({time.time() - t0:.0f}s)", flush=True)
cvres = pd.DataFrame(rows)
cvres.to_csv(out / "outlier_cv_results.csv", index=False)
pd.DataFrame({f"{m}|{c}": v for (m, c), v in fold_auc.items()}).assign(
    outlier_in_validation=outlier_in_val).to_csv(out / "outlier_fold_auc.csv", index=False)


def nb_test(d):
    k = len(d)
    se = np.sqrt((1 / k + rho) * d.var(ddof=1))
    t = d.mean() / se if se > 0 else 0.0
    p = 2 * stats.t.sf(abs(t), k - 1) if se > 0 else 1.0
    q = stats.t.ppf(0.975, k - 1)
    return se, t, p, d.mean() - q * se, d.mean() + q * se


pw = []
for m in MODELS:
    for a, b in combinations(CONDS, 2):
        d = fold_auc[(m, a)] - fold_auc[(m, b)]
        se, t, p, lo, hi = nb_test(d)
        naive_p = 2 * stats.t.sf(abs(d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))), len(d) - 1) if d.std() > 0 else 1.0
        pw.append(dict(model=m, comparison=f"{a} - {b}", mean_diff=d.mean(), sd_diff=d.std(ddof=1),
                       se_corrected=se, t=t, p_corrected=p, ci95_lo=lo, ci95_hi=hi, p_naive=naive_p,
                       frac_folds_identical=float(np.mean(np.abs(d) < 1e-12)),
                       mean_diff_outlier_val_folds=d[outlier_in_val].mean(),
                       mean_diff_other_folds=d[~outlier_in_val].mean()))
pw = pd.DataFrame(pw)
# Holm-Bonferroni over all 30 tests (family = whole study)
order = np.argsort(pw.p_corrected.values)
m_tests = len(pw)
holm = np.empty(m_tests)
running = 0.0
for rank, idx in enumerate(order):
    running = max(running, min(1.0, (m_tests - rank) * pw.p_corrected.values[idx]))
    holm[idx] = running
pw["p_holm"] = holm
qb = stats.t.ppf(1 - 0.05 / (2 * m_tests), 49)
pw["ci_bonf_lo"] = pw.mean_diff - qb * pw.se_corrected
pw["ci_bonf_hi"] = pw.mean_diff + qb * pw.se_corrected
pw.to_csv(out / "outlier_pairwise_tests.csv", index=False)
print(f"Part A done ({time.time() - t0:.0f}s)", flush=True)

# ------------------------------------------------------------------ Part B: paired bootstrap, L1 & L2
B = 1000
rng = np.random.default_rng(2026)
boot_idx = [rng.integers(0, n, n) for _ in range(B)]


def coefs_for(idx):
    res = {}
    for c in CONDS:
        for m in ("LR-L1", "LR-L2"):
            pipe = clone(model(m, c)).fit(X.iloc[idx], y[idx])
            names = [f.split("__", 1)[1] for f in pipe.named_steps["pre"].get_feature_names_out()]
            w = pipe.named_steps["clf"].coef_.ravel()
            res[(m, c)] = dict(zip(names, w))
    return res


full = coefs_for(np.arange(n))
boots = Parallel(n_jobs=2)(delayed(coefs_for)(ix) for ix in boot_idx)
feats = list(full[("LR-L2", "CLEAN")].keys())
W = {key: pd.DataFrame([b[key] for b in boots]).reindex(columns=feats) for key in full}
print(f"Part B bootstraps done ({time.time() - t0:.0f}s)", flush=True)

stab = []
for (m, c), Wm in W.items():
    for f in feats:
        col = Wm[f]
        if col.isna().all():
            continue
        ref = full[(m, "CLEAN")][f]
        ref_boot = W[(m, "CLEAN")][f]
        pos, neg = (col > EPS).mean(), (col < -EPS).mean()
        stab.append(dict(model=m, condition=c, feature=f, coef_full=full[(m, c)].get(f, np.nan),
                         coef_full_clean=ref, boot_mean=col.mean(), boot_sd=col.std(),
                         ci_lo=col.quantile(.025), ci_hi=col.quantile(.975),
                         sign_consistency=max(pos, neg), frac_zero=(col.abs() <= EPS).mean(),
                         frac_sign_disagree_with_clean_same_boot=float(
                             (np.sign(col.where(col.abs() > EPS, 0)) != np.sign(ref_boot.where(ref_boot.abs() > EPS, 0))).mean())))
stab = pd.DataFrame(stab)
stab.to_csv(out / "outlier_coef_stability.csv", index=False)


def jaccard_mean(Wm, cols, n_pairs=400):
    S = (Wm[cols].abs() > EPS).values
    r = np.random.default_rng(0)
    J = []
    for _ in range(n_pairs):
        a, b = r.choice(len(S), 2, replace=False)
        u = (S[a] | S[b]).sum()
        J.append((S[a] & S[b]).sum() / u if u else 1.0)
    return float(np.mean(J))


interp = {}
for m in ("LR-L1", "LR-L2"):
    for c in CONDS:
        Wm = W[(m, c)]
        numc = [f for f in num_cols(c)]
        common_num = [f for f in C.NUM if f != MF]       # comparable across all 4 conditions
        v_c, v_ref = np.array([full[(m, c)][f] for f in common_num]), np.array([full[(m, "CLEAN")][f] for f in common_num])
        d = dict(
            n_selected_full=int(sum(abs(full[(m, c)][f]) > EPS for f in numc)),
            selected_full=[f for f in numc if abs(full[(m, c)][f]) > EPS],
            jaccard_selection=jaccard_mean(Wm, numc) if m == "LR-L1" else None,
            mean_boot_sd_numeric=float(Wm[numc].std().mean()),
            mean_boot_sd_common7=float(Wm[common_num].std().mean()),
            median_sign_consistency_numeric=float(stab[(stab.model == m) & (stab.condition == c)
                                                       & stab.feature.isin(numc)].sign_consistency.median()),
            spearman_coef_vs_clean_common7=float(stats.spearmanr(v_c, v_ref).statistic),
            l2_dist_coef_vs_clean_common7=float(np.linalg.norm(v_c - v_ref)),
            top1_numeric_freq=Wm[numc].abs().idxmax(axis=1).value_counts(normalize=True).round(3).to_dict())
        interp[f"{m}|{c}"] = d
print(f"Part B summaries done ({time.time() - t0:.0f}s)", flush=True)

# ------------------------------------------------------------------ Part C: correlation & PCA per condition
struct = {}
corr_mats = {}
for c in CONDS:
    h = MFHandler(c).fit(X)
    Xc = h.transform(X)
    cols = num_cols(c)
    Z = SimpleImputer(strategy="median").fit_transform(Xc[cols])
    Zs = StandardScaler().fit_transform(Z)
    cm = pd.DataFrame(Z, columns=cols).corr()
    corr_mats[c] = cm
    pca = PCA().fit(Zs)
    off = cm.where(~np.eye(len(cm), dtype=bool))
    s = dict(pc1=float(pca.explained_variance_ratio_[0]), pc2=float(pca.explained_variance_ratio_[1]),
             evr=[float(v) for v in pca.explained_variance_ratio_],
             mean_abs_offdiag_r=float(off.abs().stack().mean()), max_abs_r=float(off.abs().max().max()),
             condition_number=float(np.linalg.cond(np.corrcoef(Zs.T))),
             r_failure={f: float(np.corrcoef(pd.DataFrame(Z, columns=cols)[f], y)[0, 1]) for f in cols})
    if MF in cols:
        s["r_mf_debris"] = float(cm.loc[MF, "surface_debris"])
        s["mean_abs_r_mf_vs_others"] = float(cm.loc[MF].drop(MF).abs().mean())
        s["pc1_loading_mf"] = float(abs(pca.components_[0][cols.index(MF)]))
        s["mf_sd_used_by_scaler"] = float(Z[:, cols.index(MF)].std())
    struct[c] = s
print(f"Part C done ({time.time() - t0:.0f}s)", flush=True)

# ------------------------------------------------------------------ Part D: SYNTHETIC stress test (supplementary)
ERR = float(X[MF].iloc[out_pos[0]])
rates = [len(out_pos) / n, 0.02, 0.05, 0.10, 0.20]
seeds = [0, 1, 2, 3, 4]
clean_rows = np.setdiff1d(np.arange(n), out_pos)
stress = []


def one_stress(rate, seed):
    rr = np.random.default_rng(100 + seed)
    k = int(round(rate * n)) - len(out_pos)
    Xs = X.copy()
    if k > 0:
        pick = rr.choice(clean_rows, k, replace=False)
        Xs.iloc[pick, Xs.columns.get_loc(MF)] = ERR
    res = []
    for m in ("LR-L1", "LR-L2", "GB"):
        for c in CONDS:
            s = cross_validate(model(m, c), Xs, y, cv=splits, scoring="roc_auc", n_jobs=1)["test_score"]
            row = dict(rate=rate, seed=seed, n_corrupted=int(len(out_pos) + max(k, 0)), model=m,
                       condition=c, auc_mean=s.mean(), auc_sd=s.std(ddof=1))
            if m.startswith("LR"):
                p = clone(model(m, c)).fit(Xs, y)
                names = [f.split("__", 1)[1] for f in p.named_steps["pre"].get_feature_names_out()]
                w = dict(zip(names, p.named_steps["clf"].coef_.ravel()))
                row.update(coef_mf=w.get(MF, np.nan), coef_debris=w["surface_debris"],
                           coef_asset=w["asset_density"], coef_flex_others_sum=sum(
                               w[f] for f in C.NUM if f in w and f != MF))
            res.append(row)
    Zs = StandardScaler().fit_transform(SimpleImputer(strategy="median").fit_transform(Xs[C.NUM]))
    pc1 = PCA().fit(Zs).explained_variance_ratio_[0]
    rmd = np.corrcoef(Xs[MF], Xs["surface_debris"])[0, 1]
    for r_ in res:
        r_.update(raw_pc1=pc1, raw_r_mf_debris=rmd)
    return res


stress_rows = Parallel(n_jobs=2)(delayed(one_stress)(r, s) for r in rates for s in seeds
                                 if not (r == rates[0] and s > 0))
stress = pd.DataFrame([x for blk in stress_rows for x in blk])
stress.to_csv(out / "outlier_stress_test.csv", index=False)
print(f"Part D done ({time.time() - t0:.0f}s)", flush=True)

# ------------------------------------------------------------------ consistency checks against the main study
main = pd.read_csv(out / "cv_results.csv")
main_auc = {"LR-L1": "LogReg-L1 | C=1", "LR-L2": "LogReg-L2 | C=1",
            "DT": "DecisionTree | criterion=gini, max_depth=5, min_samples_leaf=10",
            "NN": "NeuralNet | activation=tanh, hidden=2, alpha=1.0",
            "GB": "GradBoost | learning_rate=0.3, max_depth=3, max_iter=300"}
main_folds = np.load(out / "cv_fold_auc.npy")
checks = {}
for m, lab in main_auc.items():
    i = main.index[main.label == lab][0]
    checks[m] = dict(main_study_auc=float(main.auc_mean[i]),
                     clean_here=float(cvres.query("model==@m and condition=='CLEAN'").auc_mean.iloc[0]),
                     max_abs_fold_diff=float(np.abs(main_folds[i] - fold_auc[(m, "CLEAN")]).max()))
recomputed_mean = {f"{m}|{c}": float(fold_auc[(m, c)].mean()) for m in MODELS for c in CONDS}
assert all(abs(recomputed_mean[f"{r.model}|{r.condition}"] - r.auc_mean) < 1e-12 for r in cvres.itertuples())

summary = dict(
    setup=dict(n_train=n, n_outliers=len(out_pos), outlier_value=ERR, folds=len(splits),
               mean_train_fold=n_tr_fold, mean_val_fold=n_va_fold, rho=rho,
               folds_with_outlier_in_validation=int(outlier_in_val.sum()), bootstrap_B=B,
               test_set_used=False, n_tests_holm=m_tests),
    cv=cvres.to_dict(orient="records"),
    significant_after_holm=pw[pw.p_holm < 0.05][["model", "comparison", "mean_diff", "p_corrected", "p_holm"]].to_dict(orient="records"),
    significant_naive_uncorrected=int((pw.p_naive < 0.05).sum()),
    significant_nb_uncorrected=int((pw.p_corrected < 0.05).sum()),
    max_abs_mean_diff=float(pw.mean_diff.abs().max()),
    interpretability=interp, structure=struct, consistency_vs_main_study=checks,
    runtime_sec=round(time.time() - t0))
json.dump(summary, open(out / "outlier_summary.json", "w"), indent=1, default=float)
print(json.dumps({k: summary[k] for k in ("setup", "significant_after_holm", "significant_naive_uncorrected",
                                          "significant_nb_uncorrected", "max_abs_mean_diff",
                                          "consistency_vs_main_study")}, indent=1, default=float))
