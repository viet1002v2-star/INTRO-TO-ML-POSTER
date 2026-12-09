"""Quick EDA of urbandata.csv: types, missingness, typos, outliers, group effects."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 50)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C
# v0.6: explore the TRAINING partition only (the original version read all 456 rows,
# so test labels were visible during exploration)
df, _test_untouched = C.split(C.load(sys.argv[1]))
print("shape", df.shape)
print(df.dtypes)
print("\n--- missing per column")
print(df.isna().sum())
print("\n--- class balance")
print(df["failure"].value_counts(), df["failure"].mean())
print("\n--- duplicated rows:", df.duplicated().sum())
print("\n--- categorical levels")
for c in ["inspection_season", "inspection_window", "inspector_id"]:
    print(df[c].value_counts(dropna=False).sort_index())
num = ["material_flexibility", "structural_mass_ratio", "recent_precipitation",
       "infrastructure_age", "surface_debris", "vibration_exposure", "asset_density",
       "moisture_stress"]
print("\n--- describe")
print(df[num].describe().T)
print("\n--- top values / value counts (repeats)")
for c in num:
    vc = df[c].value_counts()
    print(c, "n_unique", df[c].nunique(), "| most common:", vc.head(3).to_dict())
print("\n--- extreme rows")
for c in num:
    q1, q3 = df[c].quantile([.25, .75])
    iqr = q3 - q1
    lo, hi = q1 - 3 * iqr, q3 + 3 * iqr
    out = df[(df[c] < lo) | (df[c] > hi)]
    print(c, f"3*IQR fence [{lo:.3f},{hi:.3f}] -> {len(out)} rows:", out[c].round(3).tolist())
print("\n--- precip == 0 rows")
z = df[df.recent_precipitation == 0]
print(len(z))
print(z[["structural_mass_ratio", "asset_density", "failure"]].describe())
print("\n--- correlations (pearson)")
print(df[num + ["failure"]].corr().round(2))
print("\n--- failure rate by group")
for c in ["inspection_season", "inspection_window", "inspector_id"]:
    g = df.groupby(c)["failure"].agg(["mean", "count"])
    print(g.round(3))
print("\n--- missing moisture_stress vs failure")
print(df.assign(ms_na=df.moisture_stress.isna()).groupby("ms_na")["failure"].agg(["mean", "count"]))
print("\n--- precip by season")
print(df.groupby("inspection_season")[num].mean().round(2))
