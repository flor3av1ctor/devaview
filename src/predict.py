# src/predict.py - apply threshold, RF_S2 and RF_S2S1 to every forest pixel and year -> loss-year maps
import json
import csv
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
import rioxarray
from scipy import ndimage

from config import FIRST_YEAR, LAST_YEAR

MODEL_DIR = Path("outputs/models")
OUT_DIR = Path("outputs/maps")
MIN_PX = 10                       # minimum mapping unit: 10 pixels = 0.1 ha
DNBR_THRESHOLD = -0.3
NAMES = ["nbr", "ndvi", "vh", "vv", "ratio"]


def read_tif(path):
    with rioxarray.open_rasterio(path) as src:
        da = src.squeeze().load()
    return da


def sieve(loss):
    """Remove connected patches smaller than MIN_PX pixels (8-neighbourhood)."""
    lab, n = ndimage.label(loss, structure=np.ones((3, 3)))
    if (n == 0):
        return loss
    sizes = ndimage.sum(loss, lab, range(1, n + 1))
    keep = np.zeros(n + 1, dtype=bool)
    keep[1:] = sizes >= MIN_PX
    return keep[lab]


# ---------------- STEP 1 inputs ----------------
mask_da = read_tif("outputs/mask/forest_mask.tif")
forest = mask_da.values == 1
rr, cc = np.nonzero(forest)                        # only forest pixels are classified
print("forest pixels:", len(rr))

layers = {}
for year in range(FIRST_YEAR, LAST_YEAR + 1):
    layers[("nbr", year)] = read_tif(f"outputs/s2/{year}_nbr.tif").values
    layers[("ndvi", year)] = read_tif(f"outputs/s2/{year}_ndvi.tif").values
    layers[("vh", year)] = read_tif(f"outputs/s1/{year}_vh_db.tif").values
    layers[("vv", year)] = read_tif(f"outputs/s1/{year}_vv_db.tif").values
    layers[("ratio", year)] = read_tif(f"outputs/s1/{year}_ratio_db.tif").values

with open(MODEL_DIR / "cv_results.json") as f:
    cv = json.load(f)
feature_sets = cv["features"]                      # {"RF_S2": [...], "RF_S2S1": [...]}
thresholds = cv["thresholds"]
models = {}
for name in feature_sets:
    models[name] = joblib.load(MODEL_DIR / f"{name}.joblib")

# ---------------- STEP 2 classify every year pair ----------------
methods = ["dNBR_threshold"] + list(models.keys())
loss_year = {}                                     # loss_year[method] = 2D map, first year of loss (0 = none)
for m in methods:
    loss_year[m] = np.zeros(forest.shape, dtype="int16")

for year in range(FIRST_YEAR + 1, LAST_YEAR + 1):
    cols = {}
    for name in NAMES:
        prev = layers[(name, year - 1)][rr, cc]
        cur = layers[(name, year)][rr, cc]
        cols[f"{name}_prev"] = prev
        cols[f"{name}_cur"] = cur
        cols[f"d{name}"] = cur - prev
    valid = np.ones(len(rr), dtype=bool)
    for k in cols:
        valid &= np.isfinite(cols[k])

    for m in methods:
        loss = np.zeros(forest.shape, dtype=bool)
        if (m == "dNBR_threshold"):
            flag = valid & (cols["dnbr"] < DNBR_THRESHOLD)
        else:
            X = pd.DataFrame({c: cols[c][valid] for c in feature_sets[m]})   # keep feature names
            proba = models[m].predict_proba(X)[:, 1]
            flag = np.zeros(len(rr), dtype=bool)
            flag[valid] = proba >= thresholds[m]
        loss[rr[flag], cc[flag]] = True
        loss = sieve(loss)
        new = loss & (loss_year[m] == 0)           # stand-replacing loss counts only once (first year)
        loss_year[m][new] = year
    print(year, "|", " | ".join(f"{m}: {int((loss_year[m] == year).sum() * 0.01)} ha" for m in methods))

# ---------------- STEP 3 save maps + mapped area table ----------------
OUT_DIR.mkdir(parents=True, exist_ok=True)
for m in methods:
    mask_da.copy(data=loss_year[m]).rio.write_nodata(0).rio.to_raster(OUT_DIR / f"{m}_loss_year.tif")

with open(OUT_DIR / "mapped_area_ha.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["year"] + methods)
    for year in range(FIRST_YEAR + 1, LAST_YEAR + 1):
        w.writerow([year] + [round(float((loss_year[m] == year).sum()) * 0.01, 2) for m in methods])
    w.writerow(["total"] + [round(float((loss_year[m] > 0).sum()) * 0.01, 2) for m in methods])

commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
with open(OUT_DIR / "maps_manifest.json", "w") as f:
    json.dump({"methods": methods, "min_mapping_unit_px": MIN_PX, "thresholds": thresholds,
               "dnbr_threshold": DNBR_THRESHOLD, "git_commit": commit}, f, indent=2)
print("saved to", OUT_DIR)
