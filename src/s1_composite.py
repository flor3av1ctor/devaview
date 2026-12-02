import json
import planetary_computer
import subprocess
import numpy as np
import rioxarray
from pystac_client import Client
from shapely.geometry import shape
from odc.stac import load
from pathlib import Path


from config import (STUDY_TILE_PATH, SEASON_START, SEASON_END,
                    S1_CATALOG, S1_COLLECTION, S1_ORBIT,CRS,RESOLUTION,
                    FIRST_YEAR, LAST_YEAR)                                   # NEW: years

# ---------------- STEP 1a choose area ----------------
with open(STUDY_TILE_PATH) as f:
    gj = json.load(f)
geom = gj["features"][0]["geometry"]
bbox = shape(geom).bounds            # (west, south, east, north)
print("bbox:", bbox)
      
cat = Client.open(S1_CATALOG, modifier=planetary_computer.sign_inplace)    # moved up from step 1b
out_dir = Path("outputs/s1")                                                # moved up from step 4
out_dir.mkdir(parents=True, exist_ok=True)
commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()

for year in range(FIRST_YEAR, LAST_YEAR + 1):                               
    # (everything below is your old code, indented one level)

    # ---------------- STEP 1B search one summer ----------------
    items = cat.search(
        collections=[S1_COLLECTION],
        intersects=geom,
        datetime=f"{year}-{SEASON_START}/{year}-{SEASON_END}",
    ).item_collection()

    # ---------------- STEP 1C keep only our orbit ----------------
    chosen = []
    for it in items:
        orbit = (str(it.properties.get("sat:orbit_state")),
                 str(it.properties.get("sat:relative_orbit")))
        if (orbit == S1_ORBIT):
            chosen.append(it)

    print(year, "| all scenes:", len(items), "| orbit", S1_ORBIT, ":", len(chosen))
    if (len(chosen) == 0):                                                 
        print("   no scenes -> skipped")
        continue

    # ---------------- STEP 2 load pixels ----------------
    ds = load(
        chosen,
        bands=["vv", "vh"],
        crs=CRS,
        resolution=RESOLUTION,
        bbox=bbox,
        groupby="solar_day",
        chunks={},
    ).compute()

    # ---------------- step 3: remove no-data, then average ----------------
    vv = ds["vv"].where(ds["vv"] > 0)        # -32768 and other invalid values -> NaN
    vh = ds["vh"].where(ds["vh"] > 0)

    vv_mean = vv.mean("time", skipna=True)   # all dates -> 1 image (average per pixel)
    vh_mean = vh.mean("time", skipna=True)
    n_obs = vh.notnull().sum("time")         # how many valid dates per pixel

    # ---------------- step 4: convert to dB and save ----------------
    vv_db = 10 * np.log10(vv_mean)        # linear -> decibels
    vh_db = 10 * np.log10(vh_mean)
    ratio_db = vh_db - vv_db              # VH/VV ratio (in dB a division becomes a subtraction)

    layers = {"vv_db": vv_db, "vh_db": vh_db, "ratio_db": ratio_db, "n_obs": n_obs.astype("int16")}
    for name in layers:
        layers[name].rio.write_crs(CRS).rio.to_raster(out_dir / f"{year}_{name}.tif")

    # manifest: which scenes + which code version produced these files
    manifest = {
        "year": year,
        "orbit": list(S1_ORBIT),
        "area": STUDY_TILE_PATH,
        "n_dates": int(ds.sizes["time"]),
        "items": [it.id for it in chosen],
        "git_commit": commit,
    }
    with open(out_dir / f"{year}_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)

    # one summary line per year (replaces the long debug prints)         
    print("   dates:", int(ds.sizes["time"]),
          "| n_obs min:", int(n_obs.min()),
          "| median VV:", round(float(vv_db.median()), 2), "dB",
          "| median VH:", round(float(vh_db.median()), 2), "dB",
          "| median VH/VV:", round(float(ratio_db.median()), 2), "dB")

print("saved to", out_dir)
