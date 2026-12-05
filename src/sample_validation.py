# src/sample_validation.py - stratified random validation sample (Olofsson et al. 2014 design)
import json
import csv
from pathlib import Path

import numpy as np
import rioxarray
from scipy import ndimage
from pyproj import Transformer

from config import CRS

SEED = 2026
N_PER_STRATUM = {1: 60, 2: 30, 3: 30}    # 1 = mapped loss (any method), 2 = 60 m buffer around it, 3 = other forest
BUFFER_PX = 6                            # 6 px = 60 m
METHODS = ["dNBR_threshold", "RF_S2", "RF_S2S1"]


def read_tif(path):
    with rioxarray.open_rasterio(path) as src:
        da = src.squeeze().load()
    return da


# ---------------- STEP 1 strata ----------------
mask_da = read_tif("outputs/mask/forest_mask.tif")
forest = mask_da.values == 1
maps = {}
for m in METHODS:
    maps[m] = read_tif(f"outputs/maps/{m}_loss_year.tif").values

union = np.zeros(forest.shape, dtype=bool)
for m in METHODS:
    union |= maps[m] > 0
buffer = ndimage.binary_dilation(union, iterations=BUFFER_PX) & ~union

strata = np.zeros(forest.shape, dtype="uint8")
strata[forest & union] = 1
strata[forest & buffer] = 2
strata[forest & (strata == 0)] = 3

pixels = {}
for h in N_PER_STRATUM:
    pixels[h] = int((strata == h).sum())
total = sum(pixels.values())
print("stratum pixels:", pixels)

# ---------------- STEP 2 random points in each stratum ----------------
rng = np.random.default_rng(SEED)
t = mask_da.rio.transform()
to_ll = Transformer.from_crs(CRS, "EPSG:4326", always_xy=True)

points = []
key = []
pid = 1
for h in N_PER_STRATUM:
    rr, cc = np.nonzero(strata == h)
    pick = rng.choice(len(rr), size=N_PER_STRATUM[h], replace=False)
    for i in pick:
        r, c = int(rr[i]), int(cc[i])
        x = t.c + (c + 0.5) * t.a                   # pixel centre in metres (EPSG:32634)
        y = t.f + (r + 0.5) * t.e
        lon, lat = to_ll.transform(x, y)
        points.append({"id": pid, "x": round(x, 1), "y": round(y, 1),
                       "lon": round(lon, 6), "lat": round(lat, 6),
                       "ref_loss": "", "ref_year": "", "confidence": "", "note": ""})
        row = {"id": pid, "stratum": h, "row": r, "col": c}
        for m in METHODS:
            row[m] = int(maps[m][r, c])
        key.append(row)
        pid += 1

# shuffle so the order does not reveal the stratum
order = rng.permutation(len(points))
points = [points[i] for i in order]

# ---------------- STEP 3 save: points (blind) + key (hidden while labelling) ----------------
with open("data/validation_points.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(points[0].keys()))
    w.writeheader()
    w.writerows(points)

out_dir = Path("outputs/validation")
out_dir.mkdir(parents=True, exist_ok=True)
with open(out_dir / "validation_key.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(key[0].keys()))
    w.writeheader()
    w.writerows(key)
with open(out_dir / "strata.json", "w") as f:
    json.dump({"seed": SEED, "n_per_stratum": N_PER_STRATUM, "stratum_pixels": pixels,
               "weights": {h: pixels[h] / total for h in pixels}, "buffer_px": BUFFER_PX}, f, indent=2)

print("saved data/validation_points.csv (", len(points), "points ) and outputs/validation/")
