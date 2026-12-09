"""Small check: median vs regression imputation for the two out-of-fence material_flexibility values.
Regression imputation predicts material_flexibility from surface_debris (r = .97), fitted on the
training fold's in-fence rows only. Same 5 models, hyper-parameters and 50 folds as the outlier study;
training partition only. Paired Nadeau-Bengio tests with Holm correction over the 5 models per metric.
Usage: python -I imputation_check.py data.csv outdir"""
import sys
import json
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import numpy as np
import pandas as pd
from scipy import stats
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, brier_score_loss, log_loss
import common as C

warnings.filterwarnings("ignore")
data, out = sys.argv[1], Path(sys.argv[2])
MF, DEB = C.NUM.index("material_flexibility"), C.NUM.index("surface_debris")


class RegressionFill(BaseEstimator, TransformerMixin):
    """Fill NaN in column `target` from a linear fit on column `pred` (rows where both are present)."""

    def __init__(self, target=MF, pred=DEB):
        self.target, self.pred = target, pred

    def fit(self, X, y=None):
        A = np.asarray(X, float)
        m = ~np.isnan(A[:, self.target]) & ~np.isnan(A[:, self.pred])
        self.lr_ = LinearRegression().fit(A[m][:, [self.pred]], A[m, self.target])
        return self

    def transform(self, X):
        A = np.array(X, float, copy=True)
        m = np.isnan(A[:, self.target]) & ~np.isnan(A[:, self.pred])
        if m.any():
            A[m, self.target] = self.lr_.predict(A[m][:, [self.pred]])
        return A


def pre(scale, how):
    steps = [("fence", C.FenceToNaN((MF,)))]
    if how == "REGRESSION":
        steps.append(("reg", RegressionFill()))
    steps.append(("imp", SimpleImputer(strategy="median")))  # remaining NaN (incl. empty cells)
    if scale:
        steps.append(("sc", StandardScaler()))
    return ColumnTransformer([("num", Pipeline(steps), C.NUM), ("cat", C._cat_pipe(), C.CAT)])


EST = {"LR-L1": (True, C.lr(1.0, l1=True)), "LR-L2": (True, C.lr(1.0)),
       "DT": (False, DecisionTreeClassifier(criterion="gini", max_depth=5, min_samples_leaf=10, random_state=C.SEED)),
       "NN": (True, MLPClassifier(hidden_layer_sizes=(2,), activation="tanh", alpha=1.0, solver="lbfgs",
                                  max_iter=3000, random_state=C.SEED)),
       "GB": (False, HistGradientBoostingClassifier(learning_rate=0.3, max_depth=3, max_iter=300,
                                                    early_stopping=False, random_state=C.SEED))}
HOW = ["MEDIAN", "REGRESSION"]
raw = C.load(data)
tr_raw, _ = C.split(raw)
tr, _ = C.clean(tr_raw, {})
X, y = tr.drop(columns=[C.TARGET]), tr[C.TARGET].values
folds = list(C.cv_splitter(10).split(X, y))


def run(fi, a, b):
    rows = []
    for m, (sc, est) in EST.items():
        for h in HOW:
            p = Pipeline([("pre", pre(sc, h)), ("clf", clone(est))]).fit(X.iloc[a], y[a]).predict_proba(X.iloc[b])[:, 1]
            rows.append(dict(fold=fi, model=m, imputation=h, auc=roc_auc_score(y[b], p),
                             brier=brier_score_loss(y[b], p), logloss=log_loss(y[b], np.clip(p, 1e-15, 1 - 1e-15))))
    return rows


R = pd.DataFrame([r for rr in Parallel(n_jobs=2)(delayed(run)(i, a, b) for i, (a, b) in enumerate(folds)) for r in rr])
R.to_csv(out / "imputation_check_folds.csv", index=False)
n = len(y); k = len(folds); rho = (n / 5) / (n - n / 5)
T = []
for met in ["auc", "brier", "logloss"]:
    for m in EST:
        P = R[R.model == m].pivot(index="fold", columns="imputation", values=met)
        d = (P.REGRESSION - P.MEDIAN).values
        se = np.sqrt((1 / k + rho) * d.var(ddof=1))
        t = d.mean() / se if se > 0 else 0.0
        T.append(dict(metric=met, model=m, median=P.MEDIAN.mean(), regression=P.REGRESSION.mean(),
                      diff=d.mean(), ci_lo=d.mean() - stats.t.ppf(.975, k - 1) * se,
                      ci_hi=d.mean() + stats.t.ppf(.975, k - 1) * se,
                      p_corrected=2 * stats.t.sf(abs(t), k - 1) if se > 0 else 1.0,
                      folds_identical=int((d == 0).sum())))
T = pd.DataFrame(T)
for met in T.metric.unique():
    idx = T.index[T.metric == met]
    p = T.loc[idx, "p_corrected"].values; o = np.argsort(p); adj = np.minimum(1, np.maximum.accumulate(p[o] * (len(p) - np.arange(len(p)))))
    T.loc[idx[o], "p_holm"] = adj
T.to_csv(out / "imputation_check_tests.csv", index=False)

# imputed values for the two flagged rows when fitted on the whole training partition (descriptive)
full = pre(False, "REGRESSION").fit(X)
reg = full.named_transformers_["num"]
A = reg.named_steps["fence"].transform(X[C.NUM])
flag = np.isnan(A[:, MF]) & X.material_flexibility.notna().values
filled = reg.named_steps["reg"].transform(A)[flag, MF]
med = SimpleImputer(strategy="median").fit(A).statistics_[MF]
S = {"rows": [int(i) for i in np.where(flag)[0]], "median_fill": float(med), "regression_fill": filled.tolist(),
     "n_significant_holm": int((T.p_holm < .05).sum()), "max_abs_auc_diff": float(T[T.metric == "auc"]["diff"].abs().max())}
json.dump(S, open(out / "imputation_check_summary.json", "w"), indent=1, default=float)
print(T.round(4).to_string(index=False)); print(S)
