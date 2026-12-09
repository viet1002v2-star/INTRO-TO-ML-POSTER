"""Generate the LaTeX rows of the modelling table straight from cv_results.csv (no hand-copied numbers).
Usage: python -I model_table.py outdir  -> writes outdir/model_table_rows.tex"""
import sys
import json
from pathlib import Path
import pandas as pd

out = Path(sys.argv[1])
r = pd.read_csv(out / "cv_results.csv")
P = r.params.apply(json.loads)


def f3(x):
    s = f"{x:.3f}"
    return s[1:] if s.startswith("0") else s


def pick(fam, **kw):
    m = (r.family == fam) & P.apply(lambda p: all(p.get(k) == v for k, v in kw.items()))
    return r[m]


def best(fam):
    d = r[r.family == fam].sort_values("auc_mean")
    return d.iloc[-1]


def sweep(fam, key, values, labels, **fixed):
    aucs = []
    for v in values:
        d = pick(fam, **{key: v}, **fixed)
        assert len(d) == 1, (fam, key, v, fixed, len(d))
        aucs.append(d.auc_mean.iloc[0])
    b = max(range(len(aucs)), key=lambda i: aucs[i])
    vals = [(rf"\textbf{{{l}}}" if i == b else l) for i, l in enumerate(labels)]
    auc_s = [(rf"\textbf{{{f3(a)}}}" if i == b else f3(a)) for i, a in enumerate(aucs)]
    pad = [""] * (8 - len(values))
    return vals + pad, auc_s + pad


def head(name, fam):
    b = best(fam)
    return (rf"\multicolumn{{6}}{{@{{}}l}}{{\textbf{{{name}}}}} & "
            rf"\multicolumn{{3}}{{r@{{}}}}{{best \textbf{{{f3(b.auc_mean)}}}\,$\pm$\,{f3(b.auc_sd)}}}\\")


def row(label, cells):
    return rf"\quad {label} & " + " & ".join(cells) + r"\\"


L = []
# logistic regression: shared C row, L2 and L1 AUC rows
Cs = [0.001, 0.01, 0.1, 1, 10, 100, 1000]
Cl = [".001", ".01", ".1", "1", "10", "100", "1000"]
v2, a2 = sweep("LogReg-L2", "C", Cs, Cl)
C1 = [0.01, 0.1, 1, 10, 100]
_, a1 = sweep("LogReg-L1", "C", C1, [".01", ".1", "1", "10", "100"])
a1 = ["--"] + a1[:5] + ["--", ""]
b2, b1 = best("LogReg-L2"), best("LogReg-L1")
L.append(rf"\multicolumn{{6}}{{@{{}}l}}{{\textbf{{Logistic regression}}}} & "
         rf"\multicolumn{{3}}{{r@{{}}}}{{L2 \textbf{{{f3(b2.auc_mean)}}}\,$\pm$\,{f3(b2.auc_sd)}}}\\")
L.append(row("$C$", [Cl[i] if Cl[i] != "1" else r"\textbf{1}" for i in range(7)] + [""]))
L.append(row("L2 penalty", a2))
L.append(row("L1 penalty", a1))
L.append(r"\midrule")
# decision tree
L.append(head("Decision tree (Gini)", "DecisionTree"))
v, a = sweep("DecisionTree", "max_depth", [1, 2, 3, 4, 5, 6, 8, None],
             ["1", "2", "3", "4", "5", "6", "8", r"$\infty$"], criterion="gini", min_samples_leaf=10)
L.append(row("max depth", v)); L.append(row("AUC", a))
v, a = sweep("DecisionTree", "min_samples_leaf", [1, 5, 10, 20, 40], ["1", "5", "10", "20", "40"],
             criterion="gini", max_depth=5)
L.append(row("min leaf", v)); L.append(row("AUC", a))
L.append(r"\midrule")
# neural net
L.append(head("Neural net (MLP, tanh, L-BFGS)", "NeuralNet"))
v, a = sweep("NeuralNet", "hidden", ["1", "2", "4", "8", "16", "32", "16-8"],
             ["1", "2", "4", "8", "16", "32", "16-8"], activation="tanh", alpha=1.0)
L.append(row("hidden units", v)); L.append(row("AUC", a))
v, a = sweep("NeuralNet", "alpha", [1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0, 30.0],
             [r"$10^{-4}$", r"$10^{-3}$", ".01", ".1", "1", "10", "30"], activation="tanh", hidden="2")
L.append(row(r"L2 $\alpha$", v)); L.append(row("AUC", a))
L.append(r"\midrule")
# extras: name | range (n settings) | best setting | best AUC
extras = [("Grad.\\ boosting", "GradBoost", "rate .3, depth 3"),
          ("Random forest", "RandomForest", ""),
          ("SVM, RBF", "SVM-RBF", r"$C$ 1, $\gamma$ .1"),
          ("Spline LR", "SplineLR", r"$C$ 1"),
          ("$k$-NN", "kNN", r"$k$ 31, distance"),
          ("Naive Bayes", "NaiveBayes", "Gaussian")]
fams = [(name, fam) for name, fam, _ in extras]
L.append(r"\multicolumn{9}{@{}l}{\textbf{Extra learners}\enspace best CV AUC (settings tried)}\\")
for k in range(0, len(fams), 2):
    cells = []
    for name, fam in fams[k:k + 2]:
        d = r[r.family == fam]
        cells.append((name, f"{f3(best(fam).auc_mean)} ({len(d)})"))
    (n1, v1), (n2, v2) = cells
    L.append(rf"\quad {n1} & \multicolumn{{3}}{{l}}{{{v1}}} & \multicolumn{{3}}{{l}}{{{n2}}} & \multicolumn{{2}}{{r@{{}}}}{{{v2}}}\\")
(out / "model_table_rows.tex").write_text("\n".join(L) + "\n")
print("\n".join(L))
base = r[r.family == "Baseline"]
print({k: f3(v) for k, v in zip(base.label, base.auc_mean)})
