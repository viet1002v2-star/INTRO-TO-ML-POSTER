"""Data-quality audit of the two material_flexibility values above the 3xIQR fence.
Training partition only (the test set is not inspected). No model is fitted to choose anything here.
Checks: exact-duplicate audit, cross-feature consistency with surface_debris, position of the other
fields, and whether the values look like a unit/scale error.
Usage: python -I data_quality.py data.csv outdir"""
import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import common as C

data, out = sys.argv[1], Path(sys.argv[2])
(out / "figs_quality").mkdir(parents=True, exist_ok=True)
raw = C.load(data)
tr_raw, _ = C.split(raw)
tr, _ = C.clean(tr_raw, {})                     # typo map only
lo, hi = C.fit_fences(tr)["material_flexibility"]
mf = tr.material_flexibility
flag = (mf < lo) | (mf > hi)
F, ok = tr[flag], tr[~flag & mf.notna()]
S = {"n_train": len(tr), "fence": [lo, hi], "n_flagged": int(flag.sum()),
     "flagged_positions_in_train": [int(i) for i in np.where(flag.values)[0]],
     "flagged_values_repr": [repr(float(v)) for v in F.material_flexibility]}

# 1) exact duplicates at full stored precision, every numeric column
dup = []
for c in C.NUM:
    v = tr[c].dropna()
    vc = v.value_counts()
    dup.append(dict(column=c, n=len(v), n_distinct=int(v.nunique()),
                    values_repeated=int((vc > 1).sum()), rows_in_repeats=int(vc[vc > 1].sum()),
                    most_repeated=float(vc.index[0]), most_repeated_count=int(vc.iloc[0])))
dup = pd.DataFrame(dup)
S["duplicate_audit"] = dup.to_dict(orient="records")
mf_ok_vc = ok.material_flexibility.value_counts()
S["mf_repeats_among_unflagged"] = int((mf_ok_vc > 1).sum())
S["flagged_identical"] = bool(F.material_flexibility.nunique() == 1)

# 2) cross-feature consistency: material_flexibility from surface_debris (unflagged rows only)
d = ok.dropna(subset=["surface_debris"])
b1, b0 = np.polyfit(d.surface_debris, d.material_flexibility, 1)
res = d.material_flexibility - (b0 + b1 * d.surface_debris)
sd = res.std(ddof=2)
S["debris_fit"] = {"slope": b1, "intercept": b0, "r": float(np.corrcoef(d.surface_debris, d.material_flexibility)[0, 1]),
                   "resid_sd": float(sd), "max_abs_std_resid_unflagged": float(np.abs(res / sd).max())}
rows = []
for i, r in F.iterrows():
    pred = b0 + b1 * r.surface_debris
    rows.append(dict(row=int(tr.index.get_loc(i)), inspector_id=int(r.inspector_id),
                     inspection_window=r.inspection_window, inspection_season=r.inspection_season,
                     failure=int(r.failure), surface_debris=r.surface_debris, mf_observed=r.material_flexibility,
                     mf_predicted_from_debris=pred, std_residual=(r.material_flexibility - pred) / sd,
                     ratio_observed_to_predicted=r.material_flexibility / pred,
                     **{f"pct_{c}": float((tr[c].dropna() <= r[c]).mean() * 100) for c in C.NUM if c != "material_flexibility"}))
F_tab = pd.DataFrame(rows)
F_tab.to_csv(out / "data_quality_flagged_rows.csv", index=False)
dup.to_csv(out / "data_quality_duplicates.csv", index=False)
S["flagged_rows"] = F_tab.to_dict(orient="records")
S["mf_share_rows_in_exact_repeats_unflagged"] = float(mf_ok_vc[mf_ok_vc > 1].sum() / mf_ok_vc.sum())
S["conclusion"] = ("Suspected gross errors, not genuine extremes: ~90 residual SD from what surface_debris "
                   "(r = .97) implies, while all other fields of both rows are mid-range. NEGATIVE CHECK: the two "
                   "values are identical to full precision, but exact repeats are common in this column "
                   "(about a fifth of unflagged rows share their value with another row), so the duplication is "
                   "NOT evidence of a placeholder. The observed/predicted ratio differs between the rows (2.91 "
                   "vs 2.84), which argues against one shared scale factor. The mechanism that produced 91.16 "
                   "cannot be determined from the data.")
json.dump(S, open(out / "data_quality_summary.json", "w"), indent=1, default=float)

# 3) figure: scatter with the fit, flagged rows marked; inset of standardised residuals
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42})
fig, (a, b) = plt.subplots(1, 2, figsize=(7.6, 2.9), gridspec_kw={"width_ratios": [1.3, 1]})
a.scatter(d.surface_debris, d.material_flexibility, s=10, color="#257de0", alpha=.6, lw=0, label="unflagged rows (n=%d)" % len(d))
xs = np.linspace(d.surface_debris.min(), d.surface_debris.max(), 2)
a.plot(xs, b0 + b1 * xs, color="#1a1a1a", lw=1, label="fit on unflagged rows (r = %.2f)" % S["debris_fit"]["r"])
a.scatter(F.surface_debris, F.material_flexibility, s=40, marker="D", color="#f47230", lw=0, label="flagged rows (value %.2f)" % F.material_flexibility.iloc[0])
a.axhline(hi, color="#8a8a8a", lw=.8, ls="--"); a.text(d.surface_debris.min(), hi + 1.5, "3×IQR fence %.1f" % hi, color="#8a8a8a", fontsize=8)
a.set_xlabel("surface_debris"); a.set_ylabel("material_flexibility"); a.legend(frameon=False, fontsize=7.5, loc="center right")
a.set_title("(a) value vs its redundant partner", loc="left", fontweight="bold", fontsize=9.5)
za = np.abs((res / sd).values)
jit = np.random.default_rng(0).uniform(-0.3, 0.3, len(za))
b.scatter(za, jit, s=8, color="#257de0", alpha=.5, lw=0, label="unflagged rows")
b.scatter(np.abs(F_tab.std_residual), [0, 0], s=40, marker="D", color="#f47230", lw=0, label="flagged rows")
b.axvline(za.max(), color="#8a8a8a", lw=.8, ls="--")
b.text(za.max() * 1.15, 0.42, "largest unflagged\n%.1f SD" % za.max(), color="#8a8a8a", fontsize=7.5, va="top")
b.set_xscale("log"); b.set_xlim(1e-3, 300); b.set_ylim(-0.5, 0.5); b.set_yticks([])
b.spines["left"].set_visible(False)
b.set_xlabel("|residual| from the debris fit, in residual SD (log)")
b.legend(frameon=False, fontsize=7.5, loc="lower left")
b.set_title("(b) flagged rows: %.0f and %.0f SD" % tuple(F_tab.std_residual), loc="left", fontweight="bold", fontsize=9.5)
fig.text(0, -0.04, "Training partition only. Fit and residual SD use the %d unflagged rows." % len(d), color="#8a8a8a", fontsize=8)
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(out / "figs_quality" / f"fig_data_quality.{ext}", dpi=200, bbox_inches="tight")
print(dup.to_string(index=False)); print(F_tab.round(3).T.to_string()); print(json.dumps(S["debris_fit"], indent=1))
