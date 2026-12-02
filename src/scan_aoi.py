# src/scan_aoi.py - quick, coarse (60 m) scan of the whole AOI to find where forest loss is concentrated
import json
import numpy as np
import xarray as xr
import planetary_computer
import matplotlib.pyplot as plt
from scipy import ndimage
from pyproj import Transformer
from pystac_client import Client
from shapely.geometry import shape
from odc.stac import load
from pathlib import Path


from config import (AOI_PATH, SEASON_START, SEASON_END, S2_CATALOG, S2_COLLECTION,
                    S1_CATALOG, CLOUD_MAX, CRS, FIRST_YEAR, LAST_YEAR)

SCAN_RES = 60                 # coarse pixels -> 36x less data than 10 m, fast
WINDOW_KM = 10                # size of the study tile we are looking for
LOSS_DROP = -0.25             # NBR drop between consecutive summers that counts as "loss"

# ---------------- STEP 1a choose area ----------------
with open(AOI_PATH) as f:
    gj = json.load(f)
geom = gj["features"][0]["geometry"]
bbox = shape(geom).bounds
print("AOI bbox:", bbox)

# ---------------- STEP 1b forest mask at 60 m ----------------
pc = Client.open(S1_CATALOG, modifier=planetary_computer.sign_inplace)
wc_items = pc.search(collections=["esa-worldcover"], intersects=geom,
                     datetime="2020-01-01/2020-12-31").item_collection()
wc = load(wc_items, bands=["map"], crs=CRS, resolution=SCAN_RES, bbox=bbox,
          resampling="nearest", chunks={}).compute()["map"].isel(time=0)
forest = (wc == 10).values
print("forest share in AOI:", round(100 * forest.mean(), 1), "%")

# ---------------- STEP 2 coarse NBR summer median per year ----------------
cat = Client.open(S2_CATALOG)
nbr = {}
for year in range(FIRST_YEAR, LAST_YEAR + 1):
    items = cat.search(collections=[S2_COLLECTION], intersects=geom,
                       datetime=f"{year}-{SEASON_START}/{year}-{SEASON_END}",
                       query={"eo:cloud_cover": {"lte": CLOUD_MAX}}).item_collection()
    ds = load(items, bands=["nir", "swir22", "scl"], crs=CRS, resolution=SCAN_RES,
              bbox=bbox, groupby="solar_day", chunks={}).compute()
    valid = ds["scl"].isin([4, 5])
    nir = ds["nir"].astype("float32").where(valid & (ds["nir"] > 0))
    swir = ds["swir22"].astype("float32").where(valid & (ds["swir22"] > 0))
    nbr[year] = ((nir - swir) / (nir + swir)).median("time", skipna=True).values
    print(year, "| scenes:", len(items))

x = ds["x"].values
y = ds["y"].values

# ---------------- STEP 3 strongest year-to-year drop, inside forest ----------------
drops = []
for year in range(FIRST_YEAR + 1, LAST_YEAR + 1):
    drops.append(nbr[year] - nbr[year - 1])
max_drop = np.nanmin(np.stack(drops), axis=0)          # most negative drop of any year
loss = (max_drop < LOSS_DROP) & forest
print("forest pixels with a strong drop in some year:", round(100 * loss.sum() / forest.sum(), 2), "%")

# ---------------- STEP 4 find the 10 x 10 km window with the most loss ----------------
win = int(WINDOW_KM * 1000 / SCAN_RES)
density = ndimage.uniform_filter(loss.astype("float32"), size=win, mode="constant")
half = win // 2
density[:half, :] = 0
density[-half:, :] = 0
density[:, :half] = 0
density[:, -half:] = 0
r, c = np.unravel_index(np.argmax(density), density.shape)
print("best window: loss share", round(100 * float(density[r, c]), 2), "% of pixels")

cx, cy = x[c], y[r]
to_ll = Transformer.from_crs(CRS, "EPSG:4326", always_xy=True)
w, s = to_ll.transform(cx - WINDOW_KM * 500, cy - WINDOW_KM * 500)
e, n = to_ll.transform(cx + WINDOW_KM * 500, cy + WINDOW_KM * 500)
print("suggested study tile (lon/lat): west %.3f south %.3f east %.3f north %.3f" % (w, s, e, n))

# ---------------- STEP 5 picture ----------------
out_dir = Path("outputs/scan")
out_dir.mkdir(parents=True, exist_ok=True)
fig, ax = plt.subplots(1, 2, figsize=(13, 6))
ax[0].imshow(np.where(forest, max_drop, np.nan), cmap="RdBu", vmin=-0.5, vmax=0.5,
             extent=[x[0], x[-1], y[-1], y[0]])
ax[0].set_title("Strongest yearly NBR drop 2018-2026 (forest only, 60 m)")
ax[1].imshow(density, cmap="magma", extent=[x[0], x[-1], y[-1], y[0]])
ax[1].set_title("Loss density (10 km window)")
for a in ax:
    a.add_patch(plt.Rectangle((cx - WINDOW_KM * 500, cy - WINDOW_KM * 500),
                              WINDOW_KM * 1000, WINDOW_KM * 1000, fill=False, ec="lime", lw=2))
plt.tight_layout()
plt.savefig(out_dir / "scan_aoi.png", dpi=110)
print("saved", out_dir / "scan_aoi.png")
