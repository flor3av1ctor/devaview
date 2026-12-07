# src/figures.py - all paper figures -> outputs/figures/*.png (300 dpi)
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import rioxarray
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch

from config import FIRST_YEAR, LAST_YEAR

OUT = Path("outputs/figures")
OUT.mkdir(parents=True, exist_ok=True)
METHODS = ["dNBR_threshold", "RF_S2", "RF_S2S1"]
LABELS = {"dNBR_threshold": "dNBR threshold", "RF_S2": "RF S2", "RF_S2S1": "RF S2+S1"}
COLORS = {"dNBR_threshold": "#257de0", "RF_S2": "#f47230", "RF_S2S1": "#00b894"}   # validated categorical slots 1-3
INK, INK2, GRID = "#1a1a1a", "#6b6b6b", "#e6e6e6"
YEARS = list(range(FIRST_YEAR + 1, LAST_YEAR + 1))

matplotlib.rcParams.update({
    "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": False, "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight"})


def read_tif(path):
    with rioxarray.open_rasterio(path) as src:
        da = src.squeeze().load()
    return da


def extent_km(da):
    x, y = da.x.values, da.y.values
    return [x.min() / 1000, x.max() / 1000, y.min() / 1000, y.max() / 1000]


def ygrid(ax):
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


mask = read_tif("outputs/mask/forest_mask.tif")
forest = mask.values == 1
ext = extent_km(mask)

# ---------------- Fig 1: study tile, forest mask, validation sample ----------------
key = pd.read_csv("outputs/validation/validation_key.csv")
t = mask.rio.transform()
key["x_km"] = (t.c + (key["col"] + 0.5) * t.a) / 1000
key["y_km"] = (t.f + (key["row"] + 0.5) * t.e) / 1000

fig, ax = plt.subplots(figsize=(6, 5.6))
ax.imshow(np.where(forest, 1, 0), cmap=ListedColormap(["#f4f1ea", "#9cc79a"]), extent=ext, interpolation="nearest")
style = {1: ("o", "#d1361f", "Stratum 1: mapped loss (n=60)"),
         2: ("s", "#2370cd", "Stratum 2: 60 m buffer (n=30)"),
         3: ("^", "#1a1a1a", "Stratum 3: other forest (n=30)")}
for h in [3, 2, 1]:
    s = key[key["stratum"] == h]
    m, c, lab = style[h]
    ax.scatter(s["x_km"], s["y_km"], marker=m, s=22, facecolor=c, edgecolor="white", linewidth=0.6, label=lab)
handles = [Patch(color="#9cc79a", label="Forest (ESA WorldCover 2020)"), Patch(color="#f4f1ea", label="Non-forest")]
ax.legend(handles=handles + ax.get_legend_handles_labels()[0], loc="upper center",
          bbox_to_anchor=(0.5, -0.09), ncol=2, fontsize=8)
ax.set_xlabel("Easting (km, UTM 34N)")
ax.set_ylabel("Northing (km, UTM 34N)")
ax.set_title("Study tile (10 × 10 km), forest mask and validation sample", fontsize=10, color=INK)
fig.savefig(OUT / "fig1_study_area.png")
plt.close(fig)

# ---------------- Fig 2: loss-year maps of the three methods ----------------
cmap = plt.get_cmap("viridis", len(YEARS))
norm = BoundaryNorm(np.arange(YEARS[0] - 0.5, YEARS[-1] + 1.5), cmap.N)
fig, axes = plt.subplots(1, 3, figsize=(13, 4.8), sharey=True)
for ax, m in zip(axes, METHODS):
    ly = read_tif(f"outputs/maps/{m}_loss_year.tif").values.astype(float)
    ax.imshow(np.where(forest, 1, 0), cmap=ListedColormap(["#ffffff", "#e3e3e3"]), extent=ext, interpolation="nearest")
    im = ax.imshow(np.where(ly > 0, ly, np.nan), cmap=cmap, norm=norm, extent=ext, interpolation="nearest")
    area = np.sum(ly > 0) * 0.01
    ax.set_title(f"{LABELS[m]}  ({area:.0f} ha mapped)", fontsize=10, color=INK)
    ax.set_xlabel("Easting (km)")
axes[0].set_ylabel("Northing (km)")
cb = fig.colorbar(im, ax=axes, ticks=YEARS, fraction=0.025, pad=0.02)
cb.set_label("Year of stand-replacing loss")
fig.savefig(OUT / "fig2_loss_maps.png")
plt.close(fig)

# ---------------- Fig 3: area per year + total vs sample-based estimate ----------------
area = pd.read_csv("outputs/maps/mapped_area_ha.csv")
yearly = area[area["year"] != "total"].copy()
yearly["year"] = yearly["year"].astype(int)
with open("outputs/validation/accuracy.json") as f:
    acc = json.load(f)
est, ci = acc["estimated_loss_area_ha"], acc["estimated_loss_area_ci95_ha"]

fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [3, 1.2]})
w = 0.26
for i, m in enumerate(METHODS):
    a1.bar(yearly["year"] + (i - 1) * w, yearly[m], width=w - 0.03, color=COLORS[m], label=LABELS[m])
a1.set_xticks(YEARS)
a1.set_ylabel("Mapped loss area (ha)")
a1.set_title("Mapped forest loss per year", fontsize=10, color=INK)
a1.legend(loc="upper left")
ygrid(a1)

totals = [float(area.loc[area["year"] == "total", m].iloc[0]) for m in METHODS]
xs = np.arange(len(METHODS) + 1)
a2.bar(xs[:-1], totals, color=[COLORS[m] for m in METHODS], width=0.6)
a2.bar(xs[-1], est, color="#9c9c9c", width=0.6)
a2.errorbar(xs[-1], est, yerr=ci, color=INK, capsize=5, linewidth=1.2)
for x, v in zip(xs, totals + [est]):
    a2.text(x, v + 25, f"{v:.0f}", ha="center", va="bottom", fontsize=8, color=INK)
a2.set_xticks(xs)
a2.set_xticklabels([LABELS[m] for m in METHODS] + ["Sample\nestimate"], fontsize=8)
a2.set_ylabel("Total loss 2018–2026 (ha)")
a2.set_title("Mapped vs estimated total", fontsize=10, color=INK)
ygrid(a2)
fig.tight_layout()
fig.savefig(OUT / "fig3_area.png")
plt.close(fig)

# ---------------- Fig 4: accuracy (user's, producer's, F1) with 95% CI ----------------
res = pd.read_csv("outputs/validation/accuracy.csv")
metrics = [("UA_precision", "UA_ci", "User's accuracy\n(precision)"),
           ("PA_recall", "PA_ci", "Producer's accuracy\n(recall)"),
           ("F1", None, "F1 (loss class)")]
fig, ax = plt.subplots(figsize=(8, 4))
w = 0.26
for i, m in enumerate(METHODS):
    r = res[res["method"] == m].iloc[0]
    vals = [r[a] for a, _, _ in metrics]
    errs = [r[c] if c else 0 for _, c, _ in metrics]
    xs = np.arange(len(metrics)) + (i - 1) * w
    ax.bar(xs, vals, width=w - 0.03, color=COLORS[m], label=LABELS[m])
    ax.errorbar(xs[:2], vals[:2], yerr=errs[:2], fmt="none", ecolor=INK, capsize=3, linewidth=1)
    for x, v in zip(xs, vals):
        ax.text(x, 0.03, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5, color="white", fontweight="bold")
ax.set_xticks(np.arange(len(metrics)))
ax.set_xticklabels([lab for _, _, lab in metrics])
ax.set_ylim(0, 1.12)
ax.set_ylabel("Estimate (stratified, 95% CI)")
ax.set_title("Accuracy of the loss maps (120 validation points)", fontsize=10, color=INK)
ax.legend(loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0))
ygrid(ax)
fig.savefig(OUT / "fig4_accuracy.png")
plt.close(fig)

# ---------------- Fig 5: permutation importance ----------------
imp = pd.read_csv("outputs/models/permutation_importance.csv").sort_values("importance")
s1 = imp["feature"].str.contains("vh|vv|ratio")
fig, ax = plt.subplots(figsize=(6, 4.6))
ax.barh(imp["feature"], imp["importance"], xerr=imp["std"], color=np.where(s1, "#00b894", "#257de0"),
        height=0.65, error_kw={"ecolor": INK2, "linewidth": 0.8})
ax.legend(handles=[Patch(color="#257de0", label="Sentinel-2 feature"), Patch(color="#00b894", label="Sentinel-1 feature")],
          loc="lower right")
ax.set_xlabel("Drop in F1 when the feature is shuffled")
ax.set_title("Permutation importance, RF S2+S1", fontsize=10, color=INK)
ax.xaxis.grid(True, color=GRID, linewidth=0.6)
ax.set_axisbelow(True)
fig.savefig(OUT / "fig5_importance.png")
plt.close(fig)

# ---------------- Fig 6: time series of one confirmed loss point and one stable point ----------------
con = sqlite3.connect("data/validation.gpkg")
lab = pd.read_sql("SELECT id, ref_loss, ref_year, confidence FROM validation", con)
con.close()
for c in ["ref_loss", "ref_year", "confidence"]:
    lab[c] = pd.to_numeric(lab[c].astype(str).str.strip(), errors="coerce")
pts = key.merge(lab, on="id")
yrs = list(range(FIRST_YEAR, LAST_YEAR + 1))
nbr = {y: read_tif(f"outputs/s2/{y}_nbr.tif").values for y in yrs}
vh = {y: read_tif(f"outputs/s1/{y}_vh_db.tif").values for y in yrs}

loss_pts = pts[(pts["ref_loss"] == 1) & (pts["confidence"] == 3) & pts["ref_year"].between(2020, 2023)]
loss_pt = loss_pts.iloc[0] if len(loss_pts) else pts[pts["ref_loss"] == 1].iloc[0]
stable_pt = pts[(pts["ref_loss"] == 0) & (pts["confidence"] == 3)].iloc[0]

fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8))
for pt, colr, name in [(loss_pt, "#d1361f", f"Loss point (cut {int(loss_pt['ref_year'])})"),
                       (stable_pt, "#1a1a1a", "Stable forest point")]:
    r, c = int(pt["row"]), int(pt["col"])
    a1.plot(yrs, [nbr[y][r, c] for y in yrs], "-o", color=colr, linewidth=2, markersize=5, label=name)
    a2.plot(yrs, [vh[y][r, c] for y in yrs], "-o", color=colr, linewidth=2, markersize=5, label=name)
for a, lab_y, title in [(a1, "NBR (summer median)", "Sentinel-2 NBR"),
                        (a2, "VH backscatter (dB, summer mean)", "Sentinel-1 VH")]:
    a.axvline(loss_pt["ref_year"], color=INK2, linestyle=":", linewidth=1)
    a.set_xticks(yrs)
    a.set_ylabel(lab_y)
    a.set_title(title, fontsize=10, color=INK)
    ygrid(a)
a1.legend(loc="lower left")
fig.tight_layout()
fig.savefig(OUT / "fig6_timeseries.png")
plt.close(fig)

print("saved figures to", OUT, "| loss example id", int(loss_pt["id"]), "| stable example id", int(stable_pt["id"]))
