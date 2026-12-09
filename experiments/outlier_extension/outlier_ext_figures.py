"""Figures for experiments A-C of the outlier extension. Reads only outlier_ext_* outputs.
Usage: python -I outlier_ext_figures.py outdir"""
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
INK, GRID, MUTE = "#1a1a1a", "#d9d9d9", "#8a8a8a"
COL = {"RAW": "#257de0", "DROP": "#f47230", "CLIP": "#00b894", "CLEAN": "#f2a600", "DELETE": "#ee7fac"}
MRK = {"RAW": "o", "DROP": "s", "CLIP": "^", "CLEAN": "D", "DELETE": "v"}
CCOL = {"F1 all": "#257de0", "F2 season+mf": "#f47230", "F3 season+mf+debris": "#00b894"}
CMRK = {"F1 all": "o", "F2 season+mf": "s", "F3 season+mf+debris": "^"}
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": INK, "axes.linewidth": 0.7,
                     "pdf.fonttype": 42, "axes.titleweight": "bold", "axes.titlesize": 9.5,
                     "axes.titlelocation": "left"})
MODELS = ["LR-L1", "LR-L2", "DT", "NN", "GB"]
t = pd.read_csv(out / "outlier_ext_pairwise_tests.csv")
cal = pd.read_csv(out / "outlier_ext_calibration.csv")
S = json.load(open(out / "outlier_ext_summary.json"))
oof = np.load(out / "outlier_ext_oof.npz")
R = pd.read_csv(out / "outlier_ext_redundancy.csv")


def save(fig, name):
    fig.savefig(fd / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(fd / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def vs_clean(metric, m, c):
    r = t[(t.metric == metric) & (t.model == m) & (t.comparison == f"{c} - CLEAN")]
    if len(r):
        r = r.iloc[0]
        return r.mean_diff, r.ci95_lo, r.ci95_hi
    r = t[(t.metric == metric) & (t.model == m) & (t.comparison == f"CLEAN - {c}")].iloc[0]
    return -r.mean_diff, -r.ci95_hi, -r.ci95_lo


# A ---- paired differences vs CLEAN for AUC, Brier, log-loss
fig, axs = plt.subplots(1, 3, figsize=(8.2, 3.3), sharey=True)
y0 = np.arange(len(MODELS))[::-1]
for ax, (metric, lab) in zip(axs, [("auc", "ΔAUC (higher = better)"), ("brier", "ΔBrier (lower = better)"),
                                   ("logloss", "Δlog-loss (lower = better)")]):
    for j, c in enumerate(["RAW", "DELETE", "CLIP", "DROP"]):
        for i, m in enumerate(MODELS):
            d, lo, hi = vs_clean(metric, m, c)
            yy = y0[i] + (1.5 - j) * 0.19
            ax.plot([lo, hi], [yy, yy], color=COL[c], lw=1.8, solid_capstyle="butt")
            ax.plot(d, yy, MRK[c], color=COL[c], ms=5, mec="white", mew=0.6, label=c if (i == 0 and metric == "auc") else None)
    ax.axvline(0, color=INK, lw=0.7)
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.set_xlabel(f"{lab}\ncondition − CLEAN, NB-corrected 95% CI")
axs[0].set_yticks(y0, MODELS)
axs[0].set_title("(a) discrimination")
axs[1].set_title("(b) Brier")
axs[2].set_title("(c) log-loss")
fig.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.07))
fig.text(0, -0.08, "REAL DATA. 0 of 150 comparisons significant after Holm (50 per metric). "
         "DT/GB log-loss is dominated by predictions of exactly 0 or 1 in every condition.", color=MUTE, fontsize=8)
fig.tight_layout()
save(fig, "figA_delete_condition_three_metrics")

# B1 ---- reliability diagrams (one curve per CV repeat, then averaged per bin)
fig, axs = plt.subplots(1, 3, figsize=(8.2, 2.9))
panels = [("LR-L2", ["CLEAN", "RAW", "DELETE"]), ("NN", ["CLEAN", "RAW", "DELETE"]), ("GB", ["CLEAN", "RAW", "DELETE"])]
for ax, (m, conds) in zip(axs, panels):
    ax.plot([0, 1], [0, 1], color=GRID, lw=1)
    for c in conds:
        d = cal[(cal.model == m) & (cal.condition == c)]
        g = d.groupby("bin").agg(x=("mean_pred", "mean"), y=("obs_rate", "mean"), lo=("obs_rate", "min"),
                                 hi=("obs_rate", "max"), n=("n", "mean"))
        g = g[g.n >= 3]
        ax.fill_between(g.x, g.lo, g.hi, color=COL[c], alpha=0.12, lw=0)
        cs = S["B_calibration"]
        e = [r for r in cs if r["model"] == m and r["condition"] == c][0]
        ax.plot(g.x, g.y, marker=MRK[c], color=COL[c], lw=1.4, ms=4,
                label=f"{c}  slope {e['cal_slope_mean']:.2f}, ECE {e['ece_mean']:.3f}")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xlabel("mean predicted P(failure)")
    ax.set_title(m)
    ax.legend(frameon=False, fontsize=6.8, loc="upper left")
axs[0].set_ylabel("observed failure rate")
fig.text(0, -0.06, "REAL DATA. 10 equal-width bins; each CV repeat gives one curve over all 364 out-of-fold predictions "
         "(no row counted twice); line = mean over repeats, band = min–max.", color=MUTE, fontsize=8)
fig.tight_layout()
save(fig, "figB1_reliability_diagrams")

# B2 ---- predictions on the two real corrupted rows (both true non-failures)
fig, axs = plt.subplots(1, 2, figsize=(7.6, 2.8), sharey=True)
names = list(oof.keys())
pos = None
yv = oof["y"]
for ax, row_i in zip(axs, [0, 1]):
    for i, m in enumerate(MODELS):
        for j, c in enumerate(["CLEAN", "CLIP", "DROP", "RAW", "DELETE"]):
            P = oof[f"{m}|{c}"]
            if pos is None:
                Xmf = None
            rows = [87, 235]
            p = P[:, rows[row_i]]
            xx = i + (j - 2) * 0.15
            ax.plot(np.full(10, xx), p, MRK[c], color=COL[c], ms=3.5, alpha=0.75, mec="none",
                    label=c if (i == 0 and row_i == 0) else None)
    ax.set_xticks(range(5), MODELS)
    ax.set_ylim(-0.03, 1.03)
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.set_title(f"({'a' if row_i == 0 else 'b'}) corrupted row {rows[row_i]}, true label 0")
axs[0].set_ylabel("out-of-fold P(failure), 10 repeats")
fig.legend(frameon=False, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.07))
fig.tight_layout()
save(fig, "figB2_corrupted_rows_predictions")

# C1 ---- redundancy ablation: change vs own baseline (SYNTHETIC)
Sg = R[R.scenario != "baseline"].groupby(["config", "scenario", "rate", "fold"])[["d_auc", "d_brier", "d_logloss"]].mean().reset_index()
G = Sg.groupby(["config", "scenario", "rate"]).agg(**{f"{k}_m": (k, "mean") for k in ["d_auc", "d_brier", "d_logloss"]},
                                                  **{f"{k}_se": (k, lambda v: v.std(ddof=1) * np.sqrt(1 / 50 + 0.25)) for k in ["d_auc", "d_brier", "d_logloss"]}).reset_index()
fig, axs = plt.subplots(3, 3, figsize=(8.2, 7.0))
scen = ["train-only", "inference-only", "both"]
for r_i, (k, lab) in enumerate([("d_auc", "ΔAUC"), ("d_brier", "ΔBrier"), ("d_logloss", "Δlog-loss")]):
    for c_i, sc in enumerate(scen):
        ax = axs[r_i, c_i]
        for cfg in CCOL:
            d = G[(G.config == cfg) & (G.scenario == sc)]
            x = d.rate * 100
            ax.plot(x, d[f"{k}_m"], marker=CMRK[cfg], color=CCOL[cfg], lw=1.5, ms=4, label=cfg)
            ax.fill_between(x, d[f"{k}_m"] - 1.96 * d[f"{k}_se"], d[f"{k}_m"] + 1.96 * d[f"{k}_se"],
                            color=CCOL[cfg], alpha=0.12, lw=0)
        ax.axhline(0, color=INK, lw=0.7)
        ax.set_xscale("log")
        ax.set_xticks([0.55, 2, 5, 10, 20], ["0.55", "2", "5", "10", "20"])
        ax.grid(axis="y", color=GRID, lw=0.5)
        if r_i == 0:
            ax.set_title(sc)
        if c_i == 0:
            ax.set_ylabel(f"{lab} vs own baseline")
        if r_i == 2:
            ax.set_xlabel("% rows corrupted")
axs[0, 0].legend(frameon=False, fontsize=7.5, loc="lower left")
fig.suptitle("SYNTHETIC corruption of material_flexibility (value 91.16), LR-L2; mean over 5 paired seeds; "
             "band = NB-corrected 95% CI over 50 folds", x=0.0, ha="left", y=1.01, fontsize=8.5, color=MUTE)
fig.tight_layout()
save(fig, "figC1_redundancy_ablation_metrics")

# C2 ---- coefficient of material_flexibility relative to its own clean baseline (train-only fits)
fig, ax = plt.subplots(figsize=(4.4, 2.9))
base = R[R.scenario == "baseline"].groupby("config").coef_mf.mean()
for cfg in CCOL:
    d = R[(R.scenario == "train-only") & (R.config == cfg)].groupby("rate").coef_mf.agg(["mean", "std"])
    rel = d["mean"] / base[cfg]
    ax.plot(d.index * 100, rel, marker=CMRK[cfg], color=CCOL[cfg], lw=1.5, ms=4.5, label=f"{cfg} (baseline {base[cfg]:.2f})")
    ax.fill_between(d.index * 100, (d["mean"] - d["std"]) / base[cfg], (d["mean"] + d["std"]) / base[cfg],
                    color=CCOL[cfg], alpha=0.12, lw=0)
ax.axhline(1, color=GRID, lw=1); ax.axhline(0, color=INK, lw=0.7)
ax.set_xscale("log")
ax.set_xticks([0.55, 2, 5, 10, 20], ["0.55", "2", "5", "10", "20"])
ax.set_xlabel("% training rows corrupted")
ax.set_ylabel("coef(mf) / clean baseline")
ax.set_title("SYNTHETIC: mat. flexibility coefficient, LR-L2")
ax.legend(frameon=False, fontsize=7.2, loc="upper right")
fig.text(0, -0.1, "band = ± 1 SD across 50 folds × 5 seeds", color=MUTE, fontsize=8)
save(fig, "figC2_coefficient_vs_corruption")
print(sorted(p.name for p in fd.glob("fig[ABC]*.pdf")))
