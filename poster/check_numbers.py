"""Recompute every number quoted on the poster from the result files and assert it appears in poster.tex.
Usage: python -I check_numbers.py outdir poster.tex"""
import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd

out, tex_path = Path(sys.argv[1]), Path(sys.argv[2])
import re
tex = re.sub(r"\s+", " ", tex_path.read_text())
S = json.load(open(out / "summary.json"))
res = pd.read_csv(out / "cv_results.csv")
abl = pd.read_csv(out / "ablations.csv").set_index("setting")
comp = pd.read_csv(out / "family_comparison.csv").set_index("family")
so = pd.read_csv(out / "season_oof.csv").set_index("group")
tt = pd.DataFrame(S["threshold_tradeoff"])
coef = pd.read_csv(out / "lr_coefficients.csv").set_index("feature")
f3 = lambda x: f"{x:.3f}".lstrip("0") if x < 1 else f"{x:.3f}"
f2 = lambda x: f"{x:.2f}".lstrip("0")
pct = lambda x: f"{100 * x:.0f}"
T = S["test"]
top6 = comp.sort_values("auc", ascending=False).iloc[:6]
fams = res.family.replace({"LogReg-L1": "LR", "LogReg-L2": "LR"})
checks = {
    "positive share": (pct(S["pos_total"] / S["n_total"]) + r"\,\% positive"),
    "never-fails accuracy": (pct(1 - S["pos_total"] / S["n_total"]) + r"\,\%~[3]"),
    "train rows": f"train {S['n_train']}", "train failures": f"({S['pos_train']} failures)",
    "test rows": f"test {S['n_test']}", "test failures": f"({S['pos_test']}), untouched",
    "fit rows": f"{S['n_train'] * 4 / 5:.0f}, validate on {round(S['n_train'] / 5)} rows",
    "n settings": f"{S['n_configs']} settings", "n families": f"{fams[fams != 'Baseline'].nunique()} families",
    "season ablation": f"{f3(abl.loc['all used features (8 num + season)', 'auc'])}\\,$\\to$\\,{f3(abl.loc['- inspection_season', 'auc'])}",
    "outlier value": f"bar at {S['flag_value']:.1f}", "n flagged": f"{S['flagged_train']} rows",
    "other values": f"other {S['n_train'] - S['flagged_train']} values {S['mf_min']:.1f}--{S['mf_max_clean']:.1f})",
    "fence": f"fence ({S['fence_hi']:.1f};",
    "missing cells": f"{S['missing_cells_total']} empty cells",
    "test auc+ci": f"AUC {f3(T['auc'])} (95\\,\\% CI {f3(S['test_auc_ci'][0])}--1)",
    "test acc": f"accuracy {f3(T['acc'])}", "test bacc": f"balanced accuracy {f3(T['bacc'])}",
    "test sens": f"sensitivity {f3(T['sens'])}", "test spec": f"specificity {f3(T['spec'])}",
    "test prec": f"precision {f3(T['prec'])}", "test f1": f"F1 {f3(T['f1'])}",
    "boosting cv": f"boosting led CV ({f3(comp.auc.max())})",
    "top6 within .01": "none of the top 6 families differs significantly" if top6.p_corrected.dropna().min() > 0.05 else "XX",
    "top6 p": "$p>.2$" if top6.p_corrected.dropna().min() > 0.2 else "XX",
    "threshold": f"$t$\\,=\\,{f2(S['threshold'])})",
    "cm row OK": f"actual OK ({T['tn'] + T['fp']})   & \\textbf{{{T['tn']}}} TN & {T['fp']} FP",
    "cm row fail": f"actual fail ({T['tp'] + T['fn']}) & {T['fn']} FN           & \\textbf{{{T['tp']}}} TP",
    "spec/sens": f"spec.\\ {f3(T['spec'])}", "sens": f"sens.\\ {f3(T['sens'])}",
    "caught": f"{T['tp']} of {T['tp'] + T['fn']} failures caught with {T['fp']} false alarm",
    "borderline": "borderline (risk " + f2(min(m['p'] for m in S['test_misclassified'])) + "--" +
                  f2(max(m['p'] for m in S['test_misclassified'])),
    "t=.3 sens": f"$t$\\,=\\,.3 lifts sensitivity {f2(tt.iloc[3].sens)}\\,$\\to$\\,{f2(tt.iloc[1].sens)}",
    "fa per 100": f"for {tt.iloc[1].fp_per_100:.1f} vs {tt.iloc[3].fp_per_100:.1f} false alarms",
    "resplit": f"beats {pct(S['split_auc_pct_of_ours'])}\\,\\% of 300 re-splits (median {f3(S['split_auc_median'])})",
    "median block": f"{pct(S['median_block_p']['winter'])}\\,\\% in winter, {pct(S['median_block_p']['summer'])}\\,\\% in",
    "pc1": f"PC1 = {pct(S['pc1_var'])}\\,\\%", "max r": f"$r$ up to {f2(S['max_corr'])}",
    "minimal model": f"CV AUC {f3(S['minimal_models']['season + surface_debris'][0])}",
    "age": f"age {S['age_by_season']['summer']:.0f} vs {S['age_by_season']['winter']:.0f} in winter",
    "age p": "$p<10^{-11}$" if S["age_season_kw_p"] < 1e-11 else "XX",
    "summer FA": f"{int(so.loc['summer', 'fp'])}/{int(so.loc['summer', 'n'] - so.loc['summer', 'n_pos'])} sound summer",
    "spring miss": f"{int(so.loc['spring', 'fn'])}/{int(so.loc['spring', 'n_pos'])} spring failures missed",
    "inspector p": f"inspector effect\n  ($p$\\,=\\,{f2(S['inspector_err_p'])})",
    "title caught": f"catches {T['tp']} of {T['tp'] + T['fn']}",
}
L = json.load(open(out / "l1_vs_l2_summary.json"))
CS = pd.read_csv(out / "l1_vs_l2_coef_stability.csv").set_index("feature")
from scipy import stats as _st
_naive_p = 2 * _st.t.sf(abs(L["paired"]["mean"] / (L["paired"]["sd"] / np.sqrt(50))), 49)
checks.update({
    "l1-l2 delta": f"$\\Delta$AUC $+{f3(L['paired']['mean'])}$",
    "l1-l2 p": f"$p$\\,=\\,{f2(L['paired']['p'])} corrected (naive: {f2(_naive_p)})",
    "sign 99": f"in {pct(min(CS.loc['surface_debris','L2_signcons'], CS.loc['asset_density','L2_signcons']))}\\,\\% of 1000 bootstraps",
    "fold r": f"(fold $r$\\,=\\,{f2(L['paired']['corr'])})",
    "jaccard": f"(Jaccard {f2(L['L1_selection_jaccard']['mean'])})",
})
# data-quality cross-check (experiments/data_quality) and outlier study (experiments/outlier_sensitivity)
DQ = json.load(open(out / "data_quality_summary.json"))
fr = DQ["flagged_rows"]
OS = json.load(open(out / "outlier_summary.json"))
cvo = {(r["model"], r["condition"]): r["auc_mean"] for r in OS["cv"]}
ow = pd.read_csv(out / "outlier_pairwise_tests.csv")
p_rc = ow[(ow.model == "LR-L2") & (ow.comparison == "RAW - CLEAN")].p_corrected.iloc[0]
oc = pd.read_csv(out / "outlier_coef_stability.csv")
cmf = oc[(oc.model == "LR-L2") & (oc.condition == "RAW") & (oc.feature == "material_flexibility")].iloc[0]
neg = lambda x: ("$-$" + f2(-x)) if x < 0 else ("+" + f2(x))
checks.update({
    "dq r": f"($r$\\,=\\,{f2(DQ['debris_fit']['r'])})",
    "dq implied": f"implies {fr[0]['mf_predicted_from_debris']:.1f} and {fr[1]['mf_predicted_from_debris']:.1f}",
    "dq resid": "${>}\\,90$\\,SD" if min(abs(r["std_residual"]) for r in fr) > 90 else "XX",
    "raw vs clean auc": f"({f3(cvo[('LR-L2', 'RAW')])} vs {f3(cvo[('LR-L2', 'CLEAN')])}, $p$\\,=\\,{f2(p_rc)})",
    "mf coef flip": f"({neg(cmf.coef_full_clean)}\\,$\\to$\\,{neg(cmf.coef_full)} per SD)",
    "mf coef = main LR": "OK" if abs(cmf.coef_full_clean - coef.loc["num__material_flexibility", "coef"]) < 1e-9 else "XX",
})
tex += " OK"
bad = 0
for k, v in checks.items():
    v = re.sub(r"\s+", " ", v)
    ok = v in tex
    bad += not ok
    print(("OK  " if ok else "MISS"), f"{k:22s} {v!r}")
# r(mass ratio, failure) computed separately (train) = .589 -> '+.59'
print("\nmissing:", bad)
