"""Poster figures, drawn at final printed size so every label is exactly 12 pt (no scaling in LaTeX).
Usage: python -I figs.py data.csv outdir"""
import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import common as C

data, out = sys.argv[1], Path(sys.argv[2])
figdir = out / "figs"
figdir.mkdir(exist_ok=True)
S = json.load(open(out / "summary.json"))

INK, ACC, MUTE, ALERT = "#1a1a1a", "#2b4c7e", "#9aa5b1", "#b3412c"
plt.rcParams.update({
    "font.family": "Liberation Sans", "font.size": 12, "axes.titlesize": 12, "axes.labelsize": 12,
    "xtick.labelsize": 12, "ytick.labelsize": 12, "legend.fontsize": 12,
    "axes.edgecolor": INK, "axes.linewidth": 0.8, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
    "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
    "axes.titlelocation": "left", "axes.titleweight": "bold", "text.color": INK,
    "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
})
MM = 1 / 25.4
COLW = 128 * MM  # poster column is ~132 mm; stay a little inside it

raw = C.load(data)
tr_raw, te_raw = C.split(raw)
tr, _ = C.clean(tr_raw, C.fit_fences(tr_raw))

# ---------------------------------------------------------------- helpers
def axes_mm(fig, W, H, left, bottom, width, height):
    return fig.add_axes([left / W, bottom / H, width / W, height / H])


# ---------------------------------------------------------------- Fig 1: histogram error
W, H = 128, 50
fig = plt.figure(figsize=(W * MM, H * MM))
a = axes_mm(fig, W, H, 16, 12, 51, 29)
b = axes_mm(fig, W, H, 80, 12, 45, 29)
v = tr_raw.material_flexibility
cnt, edges, patches = a.hist(v, bins=np.arange(24, 96, 2), color=MUTE, edgecolor="white", linewidth=0.4)
for p_, left in zip(patches, edges[:-1]):
    if left >= 60:
        p_.set_facecolor(ALERT)
a.set_ylim(0, 1.12 * cnt.max())
a.set_title("Raw (training set)", loc="left", pad=7)
a.set_xlabel("material_flexibility")
a.set_ylabel("count")
a.set_xticks([30, 50, 70, 90])
a.annotate(f"2 rows = {S['flag_value']:.1f}", xy=(91.2, 2.5), xytext=(93, 0.55 * cnt.max()), color=ALERT,
           arrowprops=dict(arrowstyle="->", color=ALERT, lw=1, shrinkA=2, shrinkB=1), ha="right", va="bottom")
vc = tr.material_flexibility.dropna()
c2, _, _ = b.hist(vc, bins=np.arange(24, 42, 1), color=ACC, edgecolor="white", linewidth=0.4)
b.set_ylim(0, 1.12 * c2.max())
med = b.axvline(S["mf_median_train"], color=INK, lw=1.1, ls="--")
b.text(S["mf_median_train"] + 0.5, 1.10 * c2.max(), "median", ha="left", va="top")
b.set_title("After fix", loc="left", pad=7)
b.set_xlabel("material_flexibility")
b.set_xticks([25, 30, 35, 40])
fig.savefig(figdir / "hist_material_flexibility.pdf")
fig.savefig(figdir / "hist_material_flexibility.png", dpi=200)
plt.close(fig)

# ---------------------------------------------------------------- Fig 2: what drives the model
coef = pd.read_csv(out / "lr_coefficients.csv")
short = {"num__material_flexibility": "mat. flexibility", "num__structural_mass_ratio": "mass ratio",
         "num__recent_precipitation": "precipitation", "num__infrastructure_age": "infra. age",
         "num__surface_debris": "surface debris", "num__vibration_exposure": "vibration",
         "num__asset_density": "asset density", "num__moisture_stress": "moisture stress"}
num = coef[coef.feature.str.startswith("num__")].copy()
num["name"] = num.feature.map(short)
num = num.sort_values("coef").reset_index(drop=True)
W, H = 128, 60
fig = plt.figure(figsize=(W * MM, H * MM))
a = axes_mm(fig, W, H, 15, 10, 30, 39)
b = axes_mm(fig, W, H, 83, 14, 42, 35)
seasons = ["winter", "spring", "autumn", "summer"]
pv = [S["median_block_p"][s] for s in seasons]
a.bar(range(4), pv, color=[MUTE, MUTE, MUTE, ACC], width=0.72)
for i, p_ in enumerate(pv):
    a.text(i, p_ + 0.015, f"{100*p_:.0f}", ha="center", va="bottom")
a.set_xticks(range(4), ["W", "Sp", "A", "Su"])
a.set_ylim(0, 0.8)
a.set_yticks([0, 0.25, 0.5, 0.75], ["0", "25", "50", "75"])
a.set_ylabel("P(failure) %")
a.set_title("(a) same block", loc="left", pad=9)
y = np.arange(len(num))
st = ((num.lo > 0) | (num.hi < 0)).values
for i in range(len(num)):
    col = ACC if st[i] else MUTE
    b.plot([num.lo[i], num.hi[i]], [i, i], color=col, lw=1.8 if st[i] else 1.3, solid_capstyle="butt")
    b.plot(num.coef[i], i, "o", ms=5.5, color=col, mfc=col if st[i] else "white", mew=1.3)
b.axvline(0, color=INK, lw=0.8)
b.set_yticks(y, num.name)
b.set_ylim(-0.6, len(num) - 0.4)
b.set_xlabel("log-odds per SD")
b.set_xticks([-1, 0, 1])
b.set_xlim(-1.3, 1.85)
b.set_title("(b) coefficients, 95% CI", loc="left", pad=9, x=-0.78)
fig.savefig(figdir / "drivers.pdf")
fig.savefig(figdir / "drivers.png", dpi=200)
plt.close(fig)

for f in ["hist_material_flexibility", "drivers"]:
    import subprocess
    w = subprocess.run(["python3", "-I", "-c", f"import matplotlib.image as m; im=m.imread('{figdir}/{f}.png'); print(im.shape[1]/200*25.4, im.shape[0]/200*25.4)"],
                       capture_output=True, text=True).stdout.split()
    print(f, "final size (mm): %.1f x %.1f" % (float(w[0]), float(w[1])))
