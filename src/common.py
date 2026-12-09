"""Shared pieces: loading, rule-based cleaning, split, preprocessors, experiment grid."""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, SplineTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.dummy import DummyClassifier

SEED = 42
TARGET = "failure"
NUM = ["material_flexibility", "structural_mass_ratio", "recent_precipitation",
       "infrastructure_age", "surface_debris", "vibration_exposure", "asset_density",
       "moisture_stress"]
CAT = ["inspection_season"]
TYPO_MAP = {"inspection_season": {"sumer": "summer"},
            "inspection_window": {"morni7ng": "morning"}}
RANGE_CHECKED = ["material_flexibility"]  # the histogram-detected error


def load(path):
    return pd.read_csv(path)


def split(df):
    """Stratified 80/20 train/test split, done BEFORE any data-driven cleaning decision."""
    tr, te = train_test_split(df, test_size=0.2, stratify=df[TARGET], random_state=SEED)
    return tr.copy(), te.copy()


def fit_fences(train, cols=RANGE_CHECKED, k=3.0):
    """Q1 - k*IQR / Q3 + k*IQR fences learned on the training partition only."""
    out = {}
    for c in cols:
        q1, q3 = train[c].quantile([0.25, 0.75])
        out[c] = (q1 - k * (q3 - q1), q3 + k * (q3 - q1))
    return out


def clean(df, fences):
    """Deterministic fixes: typo map for categoricals, out-of-fence values -> NaN.
    NaNs are imputed later inside each model pipeline (median fitted on training folds)."""
    df = df.copy()
    for c, m in TYPO_MAP.items():
        df[c] = df[c].str.strip().str.lower().replace(m)
    flagged = {}
    for c, (lo, hi) in fences.items():
        bad = (df[c] < lo) | (df[c] > hi)
        flagged[c] = df.index[bad].tolist()
        df.loc[bad, c] = np.nan
    return df, flagged


def cv_splitter(n_repeats=10):
    return RepeatedStratifiedKFold(n_splits=5, n_repeats=n_repeats, random_state=SEED)


# ---------------------------------------------------------------- preprocessors
def _num_pipe(scale=True, spline=False):
    steps = [("imp", SimpleImputer(strategy="median"))]
    if spline:
        steps.append(("spl", SplineTransformer(n_knots=4, degree=3, knots="quantile")))
    if scale:
        steps.append(("sc", StandardScaler()))
    return Pipeline(steps)


def _cat_pipe():
    return Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                     ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])


def pre(num=NUM, cat=CAT, scale=True, spline=False, num_passthrough=()):
    parts = []
    if num:
        parts.append(("num", _num_pipe(scale, spline), list(num)))
    if num_passthrough:
        parts.append(("raw", _num_pipe(scale, False), list(num_passthrough)))
    if cat:
        parts.append(("cat", _cat_pipe(), list(cat)))
    return ColumnTransformer(parts)


def mk(pre_, est):
    return Pipeline([("pre", pre_), ("clf", est)])


# ---------------------------------------------------------------- experiment grid
def lr(C, l1=False):
    if l1:
        return LogisticRegression(C=C, l1_ratio=1.0, solver="saga", max_iter=20000, tol=1e-5)
    return LogisticRegression(C=C, l1_ratio=0.0, solver="lbfgs", max_iter=5000)


def experiments():
    """Return list of dicts: family, sweep, label, params, pipeline."""
    E = []

    def add(family, sweep, params, pipe):
        label = family + " | " + ", ".join(f"{k}={v}" for k, v in params.items())
        E.append(dict(family=family, sweep=sweep, label=label, params=params, pipe=pipe))

    # --- baselines
    add("Baseline", "majority", {"strategy": "prior"},
        mk(pre(), DummyClassifier(strategy="prior")))
    add("Baseline", "season-only LR", {"features": "season"},
        mk(pre(num=[]), lr(1.0)))

    # --- logistic regression
    for C in [0.001, 0.01, 0.1, 1, 10, 100, 1000]:
        add("LogReg-L2", "C", {"C": C}, mk(pre(), lr(C)))
    for C in [0.01, 0.1, 1, 10, 100]:
        add("LogReg-L1", "C", {"C": C}, mk(pre(), lr(C, l1=True)))

    # --- decision tree (full grid)
    for crit in ["gini", "entropy"]:
        for d in [1, 2, 3, 4, 5, 6, 8, None]:
            for leaf in [1, 5, 10, 20, 40]:
                add("DecisionTree", "grid", {"criterion": crit, "max_depth": d, "min_samples_leaf": leaf},
                    mk(pre(scale=False), DecisionTreeClassifier(criterion=crit, max_depth=d,
                                                               min_samples_leaf=leaf, random_state=SEED)))

    # --- neural network (MLP, L-BFGS suits small data)
    for act in ["relu", "tanh"]:
        for h in [(1,), (2,), (4,), (8,), (16,), (32,), (16, 8)]:
            for a in [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 30.0]:
                add("NeuralNet", "grid", {"activation": act, "hidden": "-".join(map(str, h)), "alpha": a},
                    mk(pre(), MLPClassifier(hidden_layer_sizes=h, activation=act, alpha=a,
                                            solver="lbfgs", max_iter=3000, random_state=SEED)))

    # --- extras
    for mf in ["sqrt", 0.5, 1.0]:
        for leaf in [1, 5, 10]:
            add("RandomForest", "grid", {"max_features": mf, "min_samples_leaf": leaf},
                mk(pre(scale=False), RandomForestClassifier(n_estimators=300, max_features=mf,
                                                            min_samples_leaf=leaf, random_state=SEED, n_jobs=1)))
    for lrate in [0.03, 0.1, 0.3]:
        for d in [1, 2, 3, 4]:
            for it in [100, 300]:
                add("GradBoost", "grid", {"learning_rate": lrate, "max_depth": d, "max_iter": it},
                    mk(pre(scale=False), HistGradientBoostingClassifier(
                        learning_rate=lrate, max_depth=d, max_iter=it, early_stopping=False,
                        random_state=SEED)))
    for C in [0.1, 1, 10, 100]:
        for g in ["scale", 0.01, 0.1]:
            add("SVM-RBF", "grid", {"C": C, "gamma": g}, mk(pre(), SVC(C=C, gamma=g, kernel="rbf")))
    for k in [5, 11, 21, 31, 51, 81]:
        for w in ["uniform", "distance"]:
            add("kNN", "grid", {"k": k, "weights": w},
                mk(pre(), KNeighborsClassifier(n_neighbors=k, weights=w)))
    add("NaiveBayes", "none", {"var_smoothing": 1e-9}, mk(pre(), GaussianNB()))
    for C in [0.01, 0.1, 1, 10]:
        add("SplineLR", "C", {"C": C}, mk(pre(spline=True), lr(C)))
    return E


def ablations(C):
    """Feature-set experiments with L2 logistic regression at a fixed C."""
    A = []
    A.append(("all used features (8 num + season)", mk(pre(), lr(C))))
    A.append(("- inspection_season", mk(pre(cat=[]), lr(C))))
    A.append(("+ inspection_window", mk(pre(cat=CAT + ["inspection_window"]), lr(C))))
    A.append(("+ inspector_id (categorical)", mk(pre(cat=CAT + ["inspector_id"]), lr(C))))
    A.append(("+ inspector_id (numeric)", mk(pre(num=NUM + ["inspector_id"]), lr(C))))
    for c in NUM:
        A.append((f"- {c}", mk(pre(num=[x for x in NUM if x != c]), lr(C))))
    A.append(("- wet/mass cluster (precip, asset_density, mass_ratio)",
              mk(pre(num=[x for x in NUM if x not in ("recent_precipitation", "asset_density",
                                                       "structural_mass_ratio")]), lr(C))))
    A.append(("- ageing cluster (age, debris)",
              mk(pre(num=[x for x in NUM if x not in ("infrastructure_age", "surface_debris")]), lr(C))))
    return A
