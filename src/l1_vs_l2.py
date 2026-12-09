"""Paired CV comparison and bootstrap coefficient stability: L1 vs L2 logistic regression (C=1).
Usage: python -I l1_vs_l2.py data.csv outdir"""
import sys, json, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
from scipy import stats
from sklearn.base import clone
import common as C
warnings.filterwarnings("ignore")
data, out = sys.argv[1], Path(sys.argv[2])
raw = C.load(data); tr_raw, _ = C.split(raw)
tr, _ = C.clean(tr_raw, {})   # typo map only; range check is fitted inside each fit (C.pre(fence=True))
X, y = tr.drop(columns=[C.TARGET]), tr[C.TARGET].values
n = len(y)

# ---- 1. paired fold differences (same 50 folds), Nadeau-Bengio corrected t
res = pd.read_csv(out / "cv_results.csv"); F = np.load(out / "cv_fold_auc.npy")
i1 = res.index[res.label == "LogReg-L1 | C=1"][0]; i2 = res.index[res.label == "LogReg-L2 | C=1"][0]
d = F[i1] - F[i2]; k = len(d); r = (n / 5) / (n - n / 5)
naive_se = d.std(ddof=1) / np.sqrt(k)
corr_se = np.sqrt((1 / k + r) * d.var(ddof=1))
t = d.mean() / corr_se; p = 2 * stats.t.sf(abs(t), k - 1)
ci = d.mean() + np.array([-1, 1]) * stats.t.ppf(.975, k - 1) * corr_se
rho = np.corrcoef(F[i1], F[i2])[0, 1]
print(f"paired d = L1-L2: mean {d.mean():+.4f}, sd {d.std(ddof=1):.4f}, corr(AUC_L1,AUC_L2) = {rho:.3f}")
print(f"  L1 better in {np.mean(d>0)*100:.0f}% of folds, tie {np.mean(d==0)*100:.0f}%")
print(f"  naive SE {naive_se:.4f} | corrected SE {corr_se:.4f} | t {t:.2f} | p {p:.3f} | 95% CI [{ci[0]:+.4f}, {ci[1]:+.4f}]")
# per-repeat means (10 repeats)
rep = d.reshape(10, 5).mean(axis=1)
print(f"  per-repeat mean diffs: min {rep.min():+.4f} max {rep.max():+.4f}, L1 ahead in {np.sum(rep>0)}/10 repeats")

# ---- 2. bootstrap coefficient stability on identical resamples
m1 = C.mk(C.pre(fence=True), C.lr(1.0, l1=True)); m2 = C.mk(C.pre(fence=True), C.lr(1.0))
names = list(clone(m2).fit(X, y).named_steps["pre"].get_feature_names_out())
B = 1000; rng = np.random.default_rng(7); W1, W2 = [], []
for b in range(B):
    idx = rng.integers(0, n, n)
    W1.append(clone(m1).fit(X.iloc[idx], y[idx]).named_steps["clf"].coef_.ravel())
    W2.append(clone(m2).fit(X.iloc[idx], y[idx]).named_steps["clf"].coef_.ravel())
W1, W2 = np.array(W1), np.array(W2)
full1 = clone(m1).fit(X, y).named_steps["clf"].coef_.ravel()
full2 = clone(m2).fit(X, y).named_steps["clf"].coef_.ravel()
eps = 1e-8
def sign_cons(W):  # share of resamples agreeing with the majority non-zero sign
    s = np.sign(np.where(np.abs(W) < eps, 0, W))
    return np.maximum((s > 0).mean(0), (s < 0).mean(0))
rows = []
for j, nm in enumerate(names):
    rows.append(dict(feature=nm.replace("num__", "").replace("cat__inspection_season_", "season="),
        L1_full=full1[j], L2_full=full2[j], L1_sd=W1[:, j].std(), L2_sd=W2[:, j].std(),
        L1_signcons=sign_cons(W1[:, [j]])[0], L2_signcons=sign_cons(W2[:, [j]])[0],
        L1_zero=(np.abs(W1[:, j]) < eps).mean(), L2_zero=(np.abs(W2[:, j]) < eps).mean(),
        L1_flip=((W1[:, j] > eps).mean() > 0) & ((W1[:, j] < -eps).mean() > 0) and min((W1[:, j] > eps).mean(), (W1[:, j] < -eps).mean()),
        L2_flip=min((W2[:, j] > eps).mean(), (W2[:, j] < -eps).mean())))
T = pd.DataFrame(rows)
T["L1_flip"] = [min((W1[:, j] > eps).mean(), (W1[:, j] < -eps).mean()) for j in range(len(names))]
pd.set_option("display.width", 220)
print("\nper-coefficient (B=1000 identical bootstrap samples):")
print(T.round(3).to_string(index=False))
num = T.feature.isin([c for c in C.NUM])
# selected-set stability for L1 (numeric features), Jaccard between resamples
S = np.abs(W1[:, :len(C.NUM)]) > eps
J = []
for a in range(200):
    for b in range(a + 1, 200):
        u = (S[a] | S[b]).sum(); J.append((S[a] & S[b]).sum() / u if u else 1)
# rank stability: how often each method ranks the same feature #1 among numerics (by |coef|)
top1 = lambda W: pd.Series(np.array(C.NUM)[np.abs(W[:, :len(C.NUM)]).argmax(1)]).value_counts(normalize=True).round(3).to_dict()
summary = dict(
    paired=dict(mean=d.mean(), sd=d.std(ddof=1), corr=rho, se_corrected=corr_se, t=t, p=p, ci=list(ci),
                frac_L1_better=float(np.mean(d > 0))),
    numeric_mean_sd=dict(L1=T[num].L1_sd.mean(), L2=T[num].L2_sd.mean()),
    numeric_mean_cv=dict(L1=(T[num].L1_sd / T[num].L1_full.abs().clip(lower=0.05)).median(),
                         L2=(T[num].L2_sd / T[num].L2_full.abs().clip(lower=0.05)).median()),
    numeric_sign_flips_gt5pct=dict(L1=int((T[num].L1_flip > .05).sum()), L2=int((T[num].L2_flip > .05).sum())),
    L1_full_zeros=[f for f, v in zip(T.feature, T.L1_full) if abs(v) < eps],
    L1_n_selected_numeric=dict(mean=float(S.sum(1).mean()), min=int(S.sum(1).min()), max=int(S.sum(1).max())),
    L1_selection_jaccard=dict(mean=float(np.mean(J)), median=float(np.median(J))),
    top1_numeric=dict(L1=top1(W1), L2=top1(W2)))
print("\nSUMMARY"); print(json.dumps(summary, indent=1, default=float))
T.to_csv(out / "l1_vs_l2_coef_stability.csv", index=False)
json.dump(summary, open(out / "l1_vs_l2_summary.json", "w"), indent=1, default=float)
