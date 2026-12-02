import json
import subprocess
import numpy as np
import xarray as xr
import rioxarray
from scipy import ndimage
from pystac_client import Client
from shapely.geometry import shape
from odc.stac import load
from pathlib import Path


from config import (STUDY_TILE_PATH, SEASON_START, SEASON_END,
                    S2_CATALOG, S2_COLLECTION, CLOUD_MAX, CRS, RESOLUTION,
                    FIRST_YEAR, LAST_YEAR)

BANDS = ["red", "nir", "swir22", "scl"]   # red = B04, nir = B08, swir22 = B12, scl = scene classification
VALID_SCL = [4, 5]                        # 4 = vegetation, 5 = bare soil  -> the only pixels we keep
CLOUD_SCL = [3, 8, 9, 10]                 # 3 = cloud shadow, 8/9 = cloud, 10 = cirrus
DILATE_PX = 2                             # grow clouds/shadows by 2 pixels (their edges are missed by SCL)

# ---------------- STEP 1a choose area ----------------
with open(STUDY_TILE_PATH) as f:
    gj = json.load(f)
geom = gj["features"][0]["geometry"]
bbox = shape(geom).bounds            # (west, south, east, north)
print("bbox:", bbox)

cat = Client.open(S2_CATALOG)
out_dir = Path("outputs/s2")
out_dir.mkdir(parents=True, exist_ok=True)
commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()

for year in range(FIRST_YEAR, LAST_YEAR + 1):

    # ---------------- STEP 1B search one summer ----------------
    items = cat.search(
        collections=[S2_COLLECTION],
        intersects=geom,
        datetime=f"{year}-{SEASON_START}/{year}-{SEASON_END}",
        query={"eo:cloud_cover": {"lte": CLOUD_MAX}},
    ).item_collection()

    # ---------------- STEP 1C split scenes by offset ----------------
    # From baseline 04.00 (Jan 2022) the pixel values carry +1000.
    # Earth Search marks scenes where it already removed it: earthsearch:boa_offset_applied = True.
    with_off = []        # still contain +1000 -> must subtract
    without_off = []     # normal values
    for it in items:
        applied = it.properties.get("earthsearch:boa_offset_applied")
        try:
            baseline = float(it.properties.get("s2:processing_baseline", "0"))
        except ValueError:
            baseline = 0.0
        if (applied is True):
            without_off.append(it)
        elif (baseline >= 4.0):
            with_off.append(it)
        else:
            without_off.append(it)

    print(year, "| scenes:", len(items), "| need offset:", len(with_off), "| ok:", len(without_off))
    if (len(items) == 0):
        print("   no scenes -> skipped")
        continue

    # ---------------- STEP 2 load pixels + convert to reflectance ----------------
    parts = []
    for group, has_offset in [(with_off, True), (without_off, False)]:
        if (len(group) == 0):
            continue
        ds = load(
            group,
            bands=BANDS,
            crs=CRS,
            resolution=RESOLUTION,
            bbox=bbox,
            groupby="solar_day",
            chunks={},
        ).compute()

        refl = {}
        for b in ["red", "nir", "swir22"]:
            dn = ds[b].astype("float32")
            dn = dn.where(dn > 0)                 # 0 = no data
            if (has_offset):
                dn = dn - 1000                    # remove the +1000 offset
            refl[b] = dn / 10000                  # digital number -> reflectance (0..1)
        refl["scl"] = ds["scl"]
        parts.append(xr.Dataset(refl))

    ds = xr.concat(parts, dim="time").sortby("time")    # all dates of the summer, in order

    # ---------------- STEP 3 cloud mask, indices, median ----------------
    scl = ds["scl"].values                             # numpy array (time, y, x)
    cloud = np.isin(scl, CLOUD_SCL)
    for t in range(cloud.shape[0]):                    # grow clouds/shadows on every date
        cloud[t] = ndimage.binary_dilation(cloud[t], iterations=DILATE_PX)
    valid = np.isin(scl, VALID_SCL) & ~cloud
    valid = xr.DataArray(valid, coords=ds["scl"].coords, dims=ds["scl"].dims)

    red = ds["red"].where(valid)
    nir = ds["nir"].where(valid)
    swir = ds["swir22"].where(valid)

    ndvi = (nir - red) / (nir + red)                   # greenness
    nbr = (nir - swir) / (nir + swir)                  # reacts strongly to bare soil -> main loss index

    ndvi_med = ndvi.median("time", skipna=True)        # all dates -> 1 image (median ignores leftover clouds)
    nbr_med = nbr.median("time", skipna=True)
    n_clear = valid.sum("time")                        # how many clear dates per pixel

    # ---------------- STEP 4 save ----------------
    layers = {"nbr": nbr_med, "ndvi": ndvi_med, "n_clear": n_clear.astype("int16")}
    for name in layers:
        layers[name].rio.write_crs(CRS).rio.to_raster(out_dir / f"{year}_{name}.tif")

    manifest = {
        "year": year,
        "area": STUDY_TILE_PATH,
        "cloud_max": CLOUD_MAX,
        "n_items": len(items),
        "n_dates": int(ds.sizes["time"]),
        "n_items_offset_removed_by_us": len(with_off),
        "items": [it.id for it in items],
        "git_commit": commit,
    }
    with open(out_dir / f"{year}_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)

    print("   dates:", int(ds.sizes["time"]),
          "| n_clear min/median:", int(n_clear.min()), "/", int(n_clear.median()),
          "| median NDVI:", round(float(ndvi_med.median()), 3),
          "| median NBR:", round(float(nbr_med.median()), 3))

print("saved to", out_dir)
