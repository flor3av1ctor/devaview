# src/features.py - training table: one row = one pixel in one loss-year pair (year-1 -> year)
import sqlite3
import numpy as np
import pandas as pd
import rioxarray
from shapely import wkb
from scipy import ndimage
from rasterio.features import rasterize

from config import FIRST_YEAR, LAST_YEAR

TRAINING_PATH = "data/training.gpkg"
OUT_PATH = "outputs/features.csv"
MAX_PX = 40            # max pixels sampled per polygon per year -> every polygon counts about equally
BLOCK_PX = 100         # 100 px = 1 km blocks for spatial cross-validation
SEED = 42

rng = np.random.default_rng(SEED)


# ---------------- helpers ----------------
def read_tif(path):
    with rioxarray.open_rasterio(path) as src:          # "with" closes the file
        da = src.squeeze().load()
    return da


def gpkg_geometry(blob):
    """GeoPackage geometry = small header + standard WKB. Skip the header, read the WKB."""
    flags = blob[3]
    envelope = (flags >> 1) & 7
    header = 8 + {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}[envelope]
    return wkb.loads(bytes(blob[header:]))


# ---------------- STEP 1 read polygons (sqlite is built into Python) ----------------
con = sqlite3.connect(TRAINING_PATH)
geom_col = con.execute("SELECT column_name FROM gpkg_geometry_columns WHERE table_name='training'").fetchone()[0]
rows = con.execute(f"SELECT fid, class, loss_year, {geom_col} FROM training").fetchall()
con.close()
print("polygons:", len(rows))

# ---------------- STEP 2 read rasters (all on the same 10 m grid) ----------------
mask_da = read_tif("outputs/mask/forest_mask.tif")
forest = mask_da.values == 1
transform = mask_da.rio.transform()
shape = forest.shape

layers = {}            # layers[(name, year)] = 2D numpy array
for year in range(FIRST_YEAR, LAST_YEAR + 1):
    layers[("nbr", year)] = read_tif(f"outputs/s2/{year}_nbr.tif").values
    layers[("ndvi", year)] = read_tif(f"outputs/s2/{year}_ndvi.tif").values
    layers[("vh", year)] = read_tif(f"outputs/s1/{year}_vh_db.tif").values
    layers[("vv", year)] = read_tif(f"outputs/s1/{year}_vv_db.tif").values
    layers[("ratio", year)] = read_tif(f"outputs/s1/{year}_ratio_db.tif").values
print("rasters loaded, grid:", shape)


def features_for(rr, cc, year):
    """Features of pixels (rr, cc) for the pair (year-1 -> year)."""
    f = {}
    for name in ["nbr", "ndvi", "vh", "vv", "ratio"]:
        prev = layers[(name, year - 1)][rr, cc]
        cur = layers[(name, year)][rr, cc]
        f[f"{name}_prev"] = prev
        f[f"{name}_cur"] = cur
        f[f"d{name}"] = cur - prev
    return f


# ---------------- STEP 3 polygons -> pixels -> rows ----------------
records = []
for fid, cls, loss_year, blob in rows:
    if (cls is None or loss_year is None):
        print("  skipped polygon", fid, "(missing class/loss_year)")
        continue

    poly = rasterize([(gpkg_geometry(blob), 1)], out_shape=shape, transform=transform, fill=0).astype(bool)
    eroded = ndimage.binary_erosion(poly)               # drop the outer ring of pixels (mixed edges)
    if (eroded.sum() >= 9):
        poly = eroded
    poly = poly & forest                                # only forest pixels
    rr_all, cc_all = np.nonzero(poly)
    if (len(rr_all) == 0):
        print("  skipped polygon", fid, "(no forest pixels)")
        continue

    # which (year, label) pairs this polygon gives
    pairs = []
    if (cls == 1):
        pairs.append((loss_year, 1))                    # the year it was cut -> loss
        for y in range(FIRST_YEAR + 1, loss_year):
            pairs.append((y, 0))                        # years before the cut -> still forest
    else:
        for y in range(FIRST_YEAR + 1, LAST_YEAR + 1):
            pairs.append((y, 0))                        # stable forest -> no loss in any year

    # spatial block of the polygon (all its pixels in the same block -> same CV fold)
    block = f"{int(rr_all.mean()) // BLOCK_PX}_{int(cc_all.mean()) // BLOCK_PX}"

    for year, label in pairs:
        n = min(MAX_PX, len(rr_all))
        pick = rng.choice(len(rr_all), size=n, replace=False)
        rr, cc = rr_all[pick], cc_all[pick]
        f = features_for(rr, cc, year)
        for i in range(n):
            row = {"fid": fid, "block": block, "year": year, "label": label,
                   "row": int(rr[i]), "col": int(cc[i])}
            for k in f:
                row[k] = float(f[k][i])
            records.append(row)

df = pd.DataFrame(records)
before = len(df)
df = df.dropna()                                        # pixels with a missing value in any layer
print("rows:", len(df), "(dropped", before - len(df), "with missing values)")
print("loss rows:", int((df["label"] == 1).sum()), "| no-loss rows:", int((df["label"] == 0).sum()))
print("spatial blocks:", df["block"].nunique())
print("loss rows per year:")
print(df[df["label"] == 1].groupby("year").size().to_string())

df.to_csv(OUT_PATH, index=False)
print("saved", OUT_PATH)
