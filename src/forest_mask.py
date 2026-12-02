import json
import subprocess
import numpy as np
import rioxarray
import planetary_computer
from pystac_client import Client
from shapely.geometry import shape
from odc.stac import load
from pathlib import Path


from config import (STUDY_TILE_PATH, S1_CATALOG, CRS, RESOLUTION)

WC_COLLECTION = "esa-worldcover"   # ESA WorldCover, 10 m global land cover (on Planetary Computer)
WC_YEAR = 2020                     # earliest WorldCover year = closest to the start of our study (2017)
TREE_CLASS = 10                    # WorldCover class 10 = "Tree cover"

# ---------------- STEP 1a choose area ----------------
with open(STUDY_TILE_PATH) as f:
    gj = json.load(f)
geom = gj["features"][0]["geometry"]
bbox = shape(geom).bounds            # (west, south, east, north)
print("bbox:", bbox)

# ---------------- STEP 1B search WorldCover ----------------
cat = Client.open(S1_CATALOG, modifier=planetary_computer.sign_inplace)   # same catalog as Sentinel-1
items = cat.search(
    collections=[WC_COLLECTION],
    intersects=geom,
    datetime=f"{WC_YEAR}-01-01/{WC_YEAR}-12-31",
).item_collection()
print("WorldCover", WC_YEAR, "| tiles:", len(items))

# ---------------- STEP 2 load pixels (same grid as S1 and S2) ----------------
ds = load(
    items,
    bands=["map"],
    crs=CRS,
    resolution=RESOLUTION,
    bbox=bbox,
    resampling="nearest",            # classes are categories -> never average them
    chunks={},
).compute()
lc = ds["map"].isel(time=0)          # only one map -> drop the time dimension

# ---------------- STEP 3 forest = tree cover ----------------
classes, counts = np.unique(lc.values, return_counts=True)
print("classes in the tile (class: % of pixels):")
for c, n in zip(classes, counts):
    print("  ", int(c), ":", round(100 * n / lc.size, 1), "%")

forest = (lc == TREE_CLASS).astype("uint8")     # 1 = forest, 0 = not forest
print("forest share:", round(100 * float(forest.mean()), 1), "%")

# ---------------- STEP 4 save ----------------
out_dir = Path("outputs/mask")
out_dir.mkdir(parents=True, exist_ok=True)
forest.rio.write_crs(CRS).rio.to_raster(out_dir / "forest_mask.tif")

commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
manifest = {
    "source": f"ESA WorldCover {WC_YEAR} (class {TREE_CLASS} = tree cover)",
    "area": STUDY_TILE_PATH,
    "forest_percent": round(100 * float(forest.mean()), 2),
    "items": [it.id for it in items],
    "git_commit": commit,
}
with open(out_dir / "forest_mask_manifest.json", "w") as f:
    json.dump(manifest, f, indent=2)

print("saved to", out_dir)
