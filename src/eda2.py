"""Second EDA pass: single-feature AUCs, season vs numeric signal, group tests."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, RepeatedStratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C
# v0.6: explore the TRAINING partition only (the original version read all 456 rows,
# so test labels were visible during exploration)
df, _test_untouched = C.split(C.load(sys.argv[1]))
df["inspection_season"] = df["inspection_season"].replace({"sumer": "summer"})
df["inspection_window"] = df["inspection_window"].replace({"morni7ng": "morning"})
df.loc[df.material_flexibility > 60, "material_flexibility"] = np.nan

num = ["material_flexibility", "structural_mass_ratio", "recent_precipitation",
       "infrastructure_age", "surface_debris", "vibration_exposure", "asset_density",
       "moisture_stress"]
y = df.failure.values
print("single-feature AUC (NaN rows dropped):")
for c in num:
    m = df[c].notna()
    print(f"  {c:24s} {roc_auc_score(y[m], df.loc[m, c]):.3f}")

print("\nchi2 tests vs failure")
for c in ["inspection_season", "inspection_window", "inspector_id"]:
    ct = pd.crosstab(df[c], df.failure)
    chi2, p, dof, _ = stats.chi2_contingency(ct)
    print(f"  {c:20s} chi2={chi2:.1f} dof={dof} p={p:.3g}")

print("\nKruskal-Wallis numeric by season (does 'when inspected' relate to block properties?)")
for c in num:
    groups = [g.dropna().values for _, g in df.groupby("inspection_season")[c]]
    h, p = stats.kruskal(*groups)
    print(f"  {c:24s} H={h:6.1f} p={p:.2g}")

print("\nfailure rate by season x debris tercile")
df["debris_t"] = pd.qcut(df.surface_debris, 3, labels=["low", "mid", "high"])
print(pd.crosstab(df.inspection_season, df.debris_t, values=df.failure, aggfunc="mean").round(2))
print(pd.crosstab(df.inspection_season, df.debris_t))

cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=0)
def lr(cols_num, cols_cat):
    pre = ColumnTransformer([
        ("n", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), cols_num),
        ("c", OneHotEncoder(handle_unknown="ignore"), cols_cat)] if cols_cat else [
        ("n", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), cols_num)])
    return make_pipeline(pre, LogisticRegression(C=1.0, max_iter=5000))

X = df[num + ["inspection_season", "inspection_window"]]
for name, cn, cc in [("numeric only", num, []),
                     ("season only", [], ["inspection_season"]),
                     ("numeric + season", num, ["inspection_season"]),
                     ("numeric + season + window", num, ["inspection_season", "inspection_window"])]:
    if not cn:
        pre = ColumnTransformer([("c", OneHotEncoder(handle_unknown="ignore"), cc)])
        mdl = make_pipeline(pre, LogisticRegression(max_iter=5000))
    else:
        mdl = lr(cn, cc)
    s = cross_val_score(mdl, X, y, cv=cv, scoring="roc_auc")
    print(f"LR {name:28s} AUC {s.mean():.3f} +- {s.std():.3f}")

for d in [2, 3, 4, 5]:
    pre = ColumnTransformer([("n", SimpleImputer(strategy="median"), num),
                             ("c", OneHotEncoder(handle_unknown="ignore"), ["inspection_season"])])
    mdl = make_pipeline(pre, DecisionTreeClassifier(max_depth=d, random_state=0))
    s = cross_val_score(mdl, X, y, cv=cv, scoring="roc_auc")
    print(f"DT depth {d} AUC {s.mean():.3f} +- {s.std():.3f}")
