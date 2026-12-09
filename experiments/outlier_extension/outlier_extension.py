"""Extension of the outlier sensitivity study: Experiments A (DELETE), B (probability quality /
calibration) and C (controlled redundancy ablation, SYNTHETIC corruption).
Reuses MFHandler/model() from outlier_sensitivity.py without re-running it.
Usage: python -I outlier_extension.py data.csv outdir
Writes: outlier_ext_fold_metrics.csv, outlier_ext_pairwise_tests.csv, outlier_ext_oof.npz,
        outlier_ext_calibration.csv, outlier_ext_corrupt_rows.csv, outlier_ext_redundancy.csv,
        outlier_ext_redundancy_tests.csv, outlier_ext_summary.json"""
import sys
import json
import time
import warnings
from itertools import combinations
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "src"))
SENS = HERE.parent / "outlier_sensitivity" / "outlier_sensitivity.py"
import numpy as np
import pandas as pd
from scipy import stats
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
import common as C

warnings.filterwarnings("ignore")
data, out = sys.argv[1], Path(sys.argv[2])
src = SENS.read_text().split("MODELS = [")[0]
ns = {"__name__": "defs", "__file__": str(SENS)}
exec(compile(src.replace("figdir.mkdir(parents=True, exist_ok=True)", ""), "defs", "exec"), ns)
MFHandler, model, MF = ns["MFHandler"], ns["model"], ns["MF"]
MODELS = ["LR-L1", "LR-L2", "DT", "NN", "GB"]
CONDS = ["RAW", "DELETE", "CLEAN", "CLIP", "DROP"]
P_EPS = 1e-15
t0 = time.time()


def brier(y, p):
    return float(np.mean((p - y) ** 2))


def logloss(y, p):
    p = np.clip(p, P_EPS, 1 - P_EPS)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def nb(d, rho):
    k = len(d)
    v = d.var(ddof=1)
    se = np.sqrt((1 / k + rho) * v)
    if se == 0:
        return 0.0, 0.0, 1.0, d.mean(), d.mean()
    t = d.mean() / se
    q = stats.t.ppf(0.975, k - 1)
    return se, t, 2 * stats.t.sf(abs(t), k - 1), d.mean() - q * se, d.mean() + q * se


def holm(p):
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (len(p) - r) * p[i]))
        adj[i] = run
    return adj


# ================================================================== data (as in the main outlier study)
raw = C.load(data)
tr_raw, _test_untouched = C.split(raw)
tr, _ = C.clean(tr_raw, fences={})
X, y = tr.drop(columns=[C.TARGET]), tr[C.TARGET].values
n = len(y)
out_pos = np.where(X[MF].values > 60)[0]
splits = list(C.cv_splitter(10).split(X, y))
rho = np.mean([len(b) for _, b in splits]) / np.mean([len(a) for a, _ in splits])


# ================================================================== A + B: one manual CV loop gives fold metrics and OOF probabilities
def run_fold(i, a, b):
    res, probs = [], {}
    for m in MODELS:
        for c in CONDS:
            Xa, ya = X.iloc[a], y[a]
            if c == "DELETE":
                h = MFHandler("RAW").fit(Xa)                      # fences from the training fold only
                keep = ~((Xa[MF] < h.lo_) | (Xa[MF] > h.hi_)).values
                Xa, ya = Xa[keep], ya[keep]
                pipe = clone(model(m, "RAW")).fit(Xa, ya)         # validation rows scored unmodified
                n_del = int((~keep).sum())
            else:
                pipe = clone(model(m, c)).fit(Xa, ya)
                n_del = 0
            p = pipe.predict_proba(X.iloc[b])[:, 1]
            probs[(m, c)] = p
            res.append(dict(fold=i, repeat=i // 5, model=m, condition=c, auc=roc_auc_score(y[b], p),
                            brier=brier(y[b], p), logloss=logloss(y[b], p), n_train=len(ya), n_deleted=n_del,
                            outliers_in_val=int(np.isin(out_pos, b).sum())))
    return res, probs


blocks = Parallel(n_jobs=2)(delayed(run_fold)(i, a, b) for i, (a, b) in enumerate(splits))
fm = pd.DataFrame([r for blk, _ in blocks for r in blk])
fm.to_csv(out / "outlier_ext_fold_metrics.csv", index=False)
oof = {key: np.full((10, n), np.nan) for key in blocks[0][1]}
for i, ((a, b), (_, probs)) in enumerate(zip(splits, blocks)):
    for key, p in probs.items():
        oof[key][i // 5, b] = p
np.savez_compressed(out / "outlier_ext_oof.npz", **{f"{m}|{c}": v for (m, c), v in oof.items()}, y=y)
print(f"A/B CV loop done ({time.time() - t0:.0f}s)", flush=True)

# consistency: the four old conditions must reproduce outlier_fold_auc.csv exactly
old = pd.read_csv(out / "outlier_fold_auc.csv")
consistency = {}
for m in MODELS:
    for c in ["RAW", "CLEAN", "CLIP", "DROP"]:
        new = fm[(fm.model == m) & (fm.condition == c)].sort_values("fold").auc.values
        consistency[f"{m}|{c}"] = float(np.abs(new - old[f"{m}|{c}"].values).max())
assert max(consistency.values()) < 1e-12, consistency

# paired tests: all 10 condition pairs x 5 models, per metric; Holm within each metric family (50 tests)
tests = []
for metric in ["auc", "brier", "logloss"]:
    block = []
    for m in MODELS:
        piv = fm[fm.model == m].pivot(index="fold", columns="condition", values=metric)
        for c1, c2 in combinations(CONDS, 2):
            d = (piv[c1] - piv[c2]).values
            se, t, p, lo, hi = nb(d, rho)
            p_naive = 2 * stats.t.sf(abs(d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))), len(d) - 1) if d.std() > 0 else 1.0
            o = fm[(fm.model == m) & (fm.condition == c1)].sort_values("fold").outliers_in_val.values
            block.append(dict(metric=metric, model=m, comparison=f"{c1} - {c2}", mean_diff=d.mean(),
                              se_corrected=se, ci95_lo=lo, ci95_hi=hi, p_corrected=p, p_naive=p_naive,
                              mean_diff_no_outlier_in_val=d[o == 0].mean(), mean_diff_outlier_in_val=d[o > 0].mean()))
    blk = pd.DataFrame(block)
    blk["p_holm"] = holm(blk.p_corrected)
    tests.append(blk)
tests = pd.concat(tests, ignore_index=True)
tests.to_csv(out / "outlier_ext_pairwise_tests.csv", index=False)

# ------------------------------------------------------------------ B: calibration on pooled OOF, one curve per repeat
BINS = np.linspace(0, 1, 11)
cal_rows, cal_sum = [], []
for (m, c), P in oof.items():
    eces, slopes, inters, bri, ll = [], [], [], [], []
    for r in range(10):
        p = P[r]
        idx = np.clip(np.digitize(p, BINS[1:-1]), 0, 9)
        ece = 0.0
        for k in range(10):
            sel = idx == k
            if sel.any():
                cal_rows.append(dict(model=m, condition=c, repeat=r, bin=k, n=int(sel.sum()),
                                     mean_pred=p[sel].mean(), obs_rate=y[sel].mean()))
                ece += sel.mean() * abs(p[sel].mean() - y[sel].mean())
        eces.append(ece)
        lg = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))).reshape(-1, 1)
        lr = LogisticRegression(C=1e6, max_iter=1000).fit(lg, y)   # recalibration: slope 1, intercept 0 = calibrated
        slopes.append(lr.coef_[0, 0]); inters.append(lr.intercept_[0])
        bri.append(brier(y, p)); ll.append(logloss(y, p))
    cal_sum.append(dict(model=m, condition=c, ece_mean=np.mean(eces), ece_sd=np.std(eces, ddof=1),
                        cal_slope_mean=np.mean(slopes), cal_slope_sd=np.std(slopes, ddof=1),
                        cal_intercept_mean=np.mean(inters), pooled_brier_mean=np.mean(bri),
                        pooled_logloss_mean=np.mean(ll)))
pd.DataFrame(cal_rows).to_csv(out / "outlier_ext_calibration.csv", index=False)
cal_sum = pd.DataFrame(cal_sum)

# the two corrupted observations, separately
cr = []
for (m, c), P in oof.items():
    for j in out_pos:
        p = P[:, j]
        ll_j = -np.log(np.clip(1 - p, P_EPS, 1)) if y[j] == 0 else -np.log(np.clip(p, P_EPS, 1))
        cr.append(dict(model=m, condition=c, row=int(j), label=int(y[j]), p_mean=p.mean(), p_min=p.min(),
                       p_max=p.max(), logloss_mean=ll_j.mean(),
                       share_of_pooled_logloss=float(ll_j.mean() / (cal_sum.query("model==@m and condition==@c").pooled_logloss_mean.iloc[0] * n))))
cr = pd.DataFrame(cr)
cr.to_csv(out / "outlier_ext_corrupt_rows.csv", index=False)
print(f"B done ({time.time() - t0:.0f}s)", flush=True)

# ================================================================== C: redundancy ablation (SYNTHETIC)
ref = tr.drop(index=tr.index[out_pos])                 # cleaned reference: the 2 real errors removed
Xr, yr = ref.drop(columns=[C.TARGET]), ref[C.TARGET].values
nr = len(yr)
splits_r = list(C.cv_splitter(10).split(Xr, yr))
rho_r = np.mean([len(b) for _, b in splits_r]) / np.mean([len(a) for a, _ in splits_r])
ERR = float(X[MF].iloc[out_pos[0]])
RATES = [2 / 364, 0.02, 0.05, 0.10, 0.20]              # identical to the earlier stress test
SEEDS = [0, 1, 2, 3, 4]
CONFIGS = {"F1 all": (C.NUM, C.CAT), "F2 season+mf": ([MF], C.CAT),
           "F3 season+mf+debris": ([MF, "surface_debris"], C.CAT)}


def lr_pipe(cfg):
    num, cat = CONFIGS[cfg]
    return C.mk(C.pre(num=num, cat=cat), C.lr(1.0))


def coef_of(pipe, name):
    names = [f.split("__", 1)[1] for f in pipe.named_steps["pre"].get_feature_names_out()]
    w = dict(zip(names, pipe.named_steps["clf"].coef_.ravel()))
    return w.get(name, np.nan)


def corrupt_mask(rate, seed):
    k = int(round(rate * nr))
    mask = np.zeros(nr, bool)
    mask[np.random.default_rng(100 + seed).choice(nr, k, replace=False)] = True
    return mask


def run_c_fold(i, a, b):
    rows = []
    Xa_clean, Xb_clean = Xr.iloc[a], Xr.iloc[b]
    for cfg in CONFIGS:
        base = clone(lr_pipe(cfg)).fit(Xa_clean, yr[a])
        pb = base.predict_proba(Xb_clean)[:, 1]
        rows.append(dict(fold=i, config=cfg, scenario="baseline", rate=0.0, seed=-1, auc=roc_auc_score(yr[b], pb),
                         brier=brier(yr[b], pb), logloss=logloss(yr[b], pb),
                         coef_mf=coef_of(base, MF), coef_debris=coef_of(base, "surface_debris")))
        for rate in RATES:
            for seed in SEEDS:
                mask = corrupt_mask(rate, seed)
                Xa_c, Xb_c = Xa_clean.copy(), Xb_clean.copy()
                Xa_c.loc[mask[a], MF] = ERR
                Xb_c.loc[mask[b], MF] = ERR
                corr_model = clone(lr_pipe(cfg)).fit(Xa_c, yr[a])
                for sc, mdl, Xv in [("train-only", corr_model, Xb_clean), ("inference-only", base, Xb_c),
                                    ("both", corr_model, Xb_c)]:
                    p = mdl.predict_proba(Xv)[:, 1]
                    rows.append(dict(fold=i, config=cfg, scenario=sc, rate=rate, seed=seed,
                                     auc=roc_auc_score(yr[b], p), brier=brier(yr[b], p), logloss=logloss(yr[b], p),
                                     coef_mf=coef_of(mdl, MF), coef_debris=coef_of(mdl, "surface_debris"),
                                     n_corrupt_train=int(mask[a].sum()), n_corrupt_val=int(mask[b].sum())))
    return rows


crows = Parallel(n_jobs=2)(delayed(run_c_fold)(i, a, b) for i, (a, b) in enumerate(splits_r))
R = pd.DataFrame([r for blk in crows for r in blk])
base = R[R.scenario == "baseline"].set_index(["fold", "config"])
for met in ["auc", "brier", "logloss", "coef_mf", "coef_debris"]:
    R[f"d_{met}"] = R[met].values - base.loc[list(zip(R.fold, R.config)), met].values
R.to_csv(out / "outlier_ext_redundancy.csv", index=False)
print(f"C done ({time.time() - t0:.0f}s)", flush=True)

# sensitivity per config/scenario/rate: fold-level deltas averaged over the 5 paired seeds
S = R[R.scenario != "baseline"].groupby(["config", "scenario", "rate", "fold"])[
    ["d_auc", "d_brier", "d_logloss", "d_coef_mf"]].mean().reset_index()
sens = S.groupby(["config", "scenario", "rate"]).agg(
    d_auc=("d_auc", "mean"), d_brier=("d_brier", "mean"), d_logloss=("d_logloss", "mean"),
    d_coef_mf=("d_coef_mf", "mean")).reset_index()
coefstab = R[R.scenario.isin(["train-only"])].groupby(["config", "rate"]).agg(
    coef_mf_mean=("coef_mf", "mean"), coef_mf_sd_across_folds_seeds=("coef_mf", "std")).reset_index()
base_coef = R[R.scenario == "baseline"].groupby("config").agg(coef_mf_base=("coef_mf", "mean"),
                                                              coef_mf_base_sd=("coef_mf", "std"))
coefstab = coefstab.join(base_coef, on="config")
# redundancy tests: difference-in-differences of fold deltas, F3 vs F2 (adding debris) and F1 vs F3
rt = []
for metric in ["d_auc", "d_brier", "d_logloss"]:
    for sc in ["train-only", "inference-only", "both"]:
        for rate in RATES:
            g = S[(S.scenario == sc) & (S.rate == rate)].pivot(index="fold", columns="config", values=metric)
            for a_, b_ in [("F3 season+mf+debris", "F2 season+mf"), ("F1 all", "F3 season+mf+debris")]:
                d = (g[a_] - g[b_]).values
                se, t, p, lo, hi = nb(d, rho_r)
                rt.append(dict(metric=metric, scenario=sc, rate=rate, comparison=f"{a_} vs {b_}",
                               did_mean=d.mean(), ci95_lo=lo, ci95_hi=hi, p_corrected=p,
                               delta_first=g[a_].mean(), delta_second=g[b_].mean()))
rt = pd.DataFrame(rt)
rt["p_holm"] = np.nan
for metric in rt.metric.unique():
    msk = rt.metric == metric
    rt.loc[msk, "p_holm"] = holm(rt.loc[msk, "p_corrected"])
rt.to_csv(out / "outlier_ext_redundancy_tests.csv", index=False)

baseline_metrics = R[R.scenario == "baseline"].groupby("config")[["auc", "brier", "logloss", "coef_mf"]].mean()
summary = dict(
    setup=dict(n_train=n, real_outliers=len(out_pos), folds=len(splits), rho=rho, conditions=CONDS,
               delete_rows_removed_per_fold=fm[fm.condition == "DELETE"].groupby("fold").n_deleted.first().value_counts().to_dict(),
               test_set_used=False, reference_n_for_C=nr, rho_C=rho_r, rates=RATES, seeds=SEEDS),
    consistency_old_conditions_max_abs_auc_diff=max(consistency.values()),
    A_metrics_mean=fm.groupby(["model", "condition"])[["auc", "brier", "logloss"]].mean().round(5).reset_index().to_dict(orient="records"),
    A_significant_after_holm=tests[tests.p_holm < 0.05][["metric", "model", "comparison", "mean_diff", "p_corrected", "p_holm"]].to_dict(orient="records"),
    A_naive_significant=tests.groupby("metric").apply(lambda d: int((d.p_naive < 0.05).sum())).to_dict(),
    B_calibration=cal_sum.round(4).to_dict(orient="records"),
    B_corrupt_rows=cr.round(4).to_dict(orient="records"),
    C_baseline=baseline_metrics.round(4).reset_index().to_dict(orient="records"),
    C_sensitivity=sens.round(5).to_dict(orient="records"),
    C_coef_stability=coefstab.round(4).to_dict(orient="records"),
    C_tests_significant_after_holm=rt[rt.p_holm < 0.05].round(5).to_dict(orient="records"),
    runtime_sec=round(time.time() - t0))
json.dump(summary, open(out / "outlier_ext_summary.json", "w"), indent=1, default=float)
print("consistency (max |AUC diff| vs earlier run):", summary["consistency_old_conditions_max_abs_auc_diff"])
print("done", summary["runtime_sec"], "s")
