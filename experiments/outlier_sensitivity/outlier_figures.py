"""Figures for the outlier sensitivity study. Reads only the outlier_* outputs.
Usage: python -I outlier_figures.py outdir"""
import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = Path(sys.argv[1])
fd = out / "figs_outlier"
fd.mkdir(exist_ok=True)
INK, GRID, MUTE = "#1a1a1a", "#d9d9d9", "#8a8a8a"
COL = {"RAW": "#257de0", "DROP": "#f47230", "CLIP": "#00b894", "CLEAN": "#f2a600"}
MRK = {"RAW": "o", "DROP": "s", "CLIP": "^", "CLEAN": "D"}
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": INK, "axes.linewidth": 0.7,
                     "pdf.fonttype": 42, "axes.titleweight": "bold", "axes.titlesize": 9.5,
                     "axes.titlelocation": "left"})
cv = pd.read_csv(out / "outlier_cv_results.csv")
pw = pd.read_csv(out / "outlier_pairwise_tests.csv")
st = pd.read_csv(out / "outlier_coef_stability.csv")
S = json.load(open(out / "outlier_summary.json"))
mech = pd.read_csv(out / "outlier_mechanism_folds.csv")
stress = pd.read_csv(out / "outlier_stress_test.csv")
MODELS = ["LR-L1", "LR-L2", "DT", "NN", "GB"]


def save(fig, name):
    fig.savefig(fd / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(fd / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


# 1 ---- paired AUC differences vs CLEAN, NB-corrected 95% CI (dark) and Holm/Bonferroni-width CI (light)
fig, ax = plt.subplots(figsize=(6.2, 3.4))
y0 = np.arange(len(MODELS))[::-1]
for j, c in enumerate(["RAW", "DROP", "CLIP"]):
    for i, m in enumerate(MODELS):
        r = pw[(pw.model == m) & (pw.comparison == f"CLEAN - {c}")]
        sgn = -1
        if r.empty:
            r = pw[(pw.model == m) & (pw.comparison == f"{c} - CLEAN")]
            sgn = 1
        r = r.iloc[0]
        d, lo, hi = sgn * r.mean_diff, sorted([sgn * r.ci95_lo, sgn * r.ci95_hi]), sorted([sgn * r.ci_bonf_lo, sgn * r.ci_bonf_hi])
        yy = y0[i] + (1 - j) * 0.24
        ax.plot(hi, [yy, yy], color=COL[c], lw=1, alpha=0.35, solid_capstyle="butt")
        ax.plot(lo, [yy, yy], color=COL[c], lw=2.2, solid_capstyle="butt")
        ax.plot(d, yy, MRK[c], color=COL[c], ms=5.5, mec="white", mew=0.8, label=c if i == 0 else None)
ax.axvline(0, color=INK, lw=0.8)
ax.set_yticks(y0, MODELS)
ax.set_xlabel("ΔAUC vs CLEAN (condition − CLEAN), mean of 50 paired folds")
ax.grid(axis="x", color=GRID, lw=0.5)
ax.legend(frameon=False, ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0))
ax.set_title("Prediction: no condition differs from CLEAN (0/30 tests after Holm)", pad=22)
ax.text(1.0, -0.2, "dark bar: Nadeau–Bengio 95% CI; light bar: Bonferroni-width CI (30 tests)",
        transform=ax.transAxes, ha="right", va="top", color=MUTE, fontsize=8)
save(fig, "fig1_auc_paired_differences")

# 2 ---- mechanism: per-fold ΔAUC (RAW − CLEAN) by number of outliers in the validation fold
fig, axs = plt.subplots(1, 2, figsize=(6.4, 2.9), gridspec_kw=dict(width_ratios=[1.25, 1]))
ax = axs[0]
rng = np.random.default_rng(0)
for k in (0, 1, 2):
    d = mech[mech.outliers_in_val == k]["d_LR-L2"].values
    ax.plot(k + rng.uniform(-0.12, 0.12, len(d)), d, "o", color=COL["RAW"], ms=4.5, alpha=0.8, mec="white", mew=0.5)
    ax.plot([k - 0.25, k + 0.25], [d.mean()] * 2, color=INK, lw=1.6)
    ax.text(k, 0.012, f"n={len(d)}", ha="center", color=MUTE, fontsize=8)
ax.axhline(0, color=GRID, lw=0.8)
ax.set_xticks([0, 1, 2], ["0 (both in train)", "1", "2 (train is clean)"])
ax.set_xlabel("outliers in the validation fold")
ax.set_ylabel("ΔAUC  RAW − CLEAN  (LR-L2)")
ax.set_ylim(-0.05, 0.016)
ax.set_title("(a) all of the RAW loss sits in 4 folds")
ax = axs[1]
v = mech[mech.outliers_in_val > 0]
both = v[v.outliers_in_val == 2]
one = v[v.outliers_in_val == 1]
pf_one = [p for s in one.p_fail_outlier_rows for p in json.loads(s)]
pf_two = [p for s in both.p_fail_outlier_rows for p in json.loads(s)]
ax.plot(one.coef_mf, [json.loads(s)[0] for s in one.p_fail_outlier_rows], "o", color=MUTE, ms=5, label="other outlier in train")
ax.plot(np.repeat(both.coef_mf.values, 2), pf_two, "o", color=COL["RAW"], ms=5, label="train fold clean")
ax.set_xlabel("coef. of material_flexibility (per SD)")
ax.set_ylabel("P(failure) for the outlier rows")
ax.set_ylim(-0.05, 1.08)
ax.legend(frameon=False, loc="center right", fontsize=8)
ax.set_title("(b) clean fit + corrupt input: P ≈ 1")
fig.text(0.0, -0.04, "Both outlier rows are true non-failures (label 0).", color=MUTE, fontsize=8)
fig.tight_layout()
save(fig, "fig2_mechanism_inference_extrapolation")

# 3 ---- interpretation: L2 coefficients per condition (bootstrap mean ± 95% CI) for key features
feats = ["material_flexibility", "surface_debris", "asset_density", "recent_precipitation", "infrastructure_age"]
lab = {"material_flexibility": "mat. flexibility", "surface_debris": "surface debris", "asset_density": "asset density",
       "recent_precipitation": "precipitation", "infrastructure_age": "infra. age"}
fig, axs = plt.subplots(1, 2, figsize=(6.6, 3.0), sharey=True)
for ax, m in zip(axs, ["LR-L2", "LR-L1"]):
    for i, f in enumerate(feats):
        for j, c in enumerate(["CLEAN", "RAW", "CLIP", "DROP"]):
            r = st[(st.model == m) & (st.condition == c) & (st.feature == f)]
            if r.empty:
                continue
            r = r.iloc[0]
            yy = len(feats) - 1 - i + (1.5 - j) * 0.17
            ax.plot([r.ci_lo, r.ci_hi], [yy, yy], color=COL[c], lw=1.6, solid_capstyle="butt")
            ax.plot(r.coef_full, yy, MRK[c], color=COL[c], ms=4.8, mec="white", mew=0.6,
                    label=c if (i == 1 and m == "LR-L2") else None)
    ax.axvline(0, color=INK, lw=0.7)
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.set_xlabel("coefficient (log-odds per SD)")
    ax.set_title(f"({'a' if m == 'LR-L2' else 'b'}) {m}")
axs[0].set_yticks(range(len(feats)), [lab[f] for f in feats][::-1])
fig.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.55, 1.07))
fig.text(0.0, -0.05, "Marker: full-training-set fit; bar: 2.5–97.5% of 1,000 bootstrap fits (same resamples for every condition).",
         color=MUTE, fontsize=8)
fig.tight_layout()
save(fig, "fig3_coefficients_by_condition")

# 4 ---- structure: correlation of material_flexibility with the other inputs; PCA spectrum
STR = S["structure"]
others = [f for f in STR["CLEAN"]["r_failure"] if f != "material_flexibility"]
fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.9), gridspec_kw=dict(width_ratios=[1.35, 1]))
ax = axs[0]
# correlations recomputed from the condition-specific matrices are not stored per pair; use r with failure + summary
x = np.arange(3)
vals = {c: [STR[c]["r_mf_debris"], STR[c]["mean_abs_r_mf_vs_others"], STR[c]["r_failure"]["material_flexibility"]]
        for c in ("RAW", "CLIP", "CLEAN")}
for j, c in enumerate(("RAW", "CLIP", "CLEAN")):
    ax.bar(x + (j - 1) * 0.26, vals[c], width=0.24, color=COL[c], label=c, edgecolor="white", linewidth=1)
    for xi, v in zip(x + (j - 1) * 0.26, vals[c]):
        ax.text(xi, v + 0.015, f"{v:.2f}", ha="center", fontsize=7.5, color=INK)
ax.set_xticks(x, ["r(mf, debris)", "mean |r(mf, other)|", "r(mf, failure)"])
ax.set_ylim(0, 1.08)
ax.legend(frameon=False, ncol=3, loc="lower center", bbox_to_anchor=(0.5, -0.32), fontsize=8)
ax.set_title("(a) two cells hide a near-duplicate")
ax = axs[1]
for c in ("RAW", "DROP", "CLIP", "CLEAN"):
    e = np.cumsum(STR[c]["evr"])[:4]
    ax.plot(range(1, 5), e, marker=MRK[c], color=COL[c], lw=1.6, ms=5, label=f"{c}  PC1 {STR[c]['pc1']:.0%}")
ax.set_xticks(range(1, 5))
ax.set_xlabel("principal components")
ax.set_ylabel("cumulative explained variance")
ax.legend(frameon=False, fontsize=7.5, loc="lower right")
ax.set_title("(b) cleaning raises redundancy")
fig.tight_layout()
save(fig, "fig4_correlation_and_pca")

# 5 ---- SYNTHETIC stress test
g = stress.groupby(["model", "condition", "rate"]).agg(auc=("auc_mean", "mean"), lo=("auc_mean", "min"),
                                                       hi=("auc_mean", "max"), coef=("coef_mf", "mean")).reset_index()
fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.7))
for ax, m in zip(axs[:2], ["LR-L2", "GB"]):
    for c in ("RAW", "DROP", "CLIP", "CLEAN"):
        d = g[(g.model == m) & (g.condition == c)]
        ax.plot(d.rate * 100, d.auc, marker=MRK[c], color=COL[c], lw=1.6, ms=4.5, label=c)
        ax.fill_between(d.rate * 100, d.lo, d.hi, color=COL[c], alpha=0.12, lw=0)
    ax.set_xscale("log")
    ax.set_xticks([0.55, 2, 5, 10, 20], ["0.55\n(real)", "2", "5", "10", "20"])
    ax.set_xlabel("% training rows corrupted")
    ax.set_title(f"({'a' if m == 'LR-L2' else 'b'}) {m}: CV AUC")
    ax.set_ylim(0.955, 0.975)
    ax.grid(axis="y", color=GRID, lw=0.5)
axs[0].legend(frameon=False, fontsize=7.5, ncol=2, loc="lower right")
ax = axs[2]
for c in ("RAW", "CLIP", "CLEAN"):
    d = g[(g.model == "LR-L2") & (g.condition == c)]
    ax.plot(d.rate * 100, d.coef, marker=MRK[c], color=COL[c], lw=1.6, ms=4.5, label=c)
ax.axhline(0, color=INK, lw=0.7)
ax.set_xscale("log")
ax.set_xticks([0.55, 2, 5, 10, 20], ["0.55", "2", "5", "10", "20"])
ax.set_xlabel("% training rows corrupted")
ax.set_title("(c) LR-L2 coef. of mat. flex.")
fig.suptitle("SYNTHETIC: extra rows set to the observed error value 91.16 (5 seeds; band = min–max)",
             x=0.0, ha="left", y=1.04, fontsize=8.5, color=MUTE)
fig.tight_layout()
save(fig, "fig5_synthetic_stress_test")
print("figures:", sorted(p.name for p in fd.glob("*.pdf")))
