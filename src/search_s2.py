import json
import csv
from pystac_client import Client

from config import (AOI_PATH, FIRST_YEAR, LAST_YEAR, SEASON_START, SEASON_END,
                    S2_CATALOG, S2_COLLECTION)

# ---------------- settings used only in this test ----------------
MIN_DATES = 10                 # minimum number of different days per summer
THRESHOLDS = [20, 40, 60]      # tile-level cloud cover limits to test (%)

# ---------------- load AOI ----------------
with open(AOI_PATH) as f:
    aoi = json.load(f)
aoi_geom = aoi["features"][0]["geometry"]

# ---------------- connect to catalog ----------------
s2_cat = Client.open(S2_CATALOG)

# ---------------- count items, dates and tiles ----------------
n_items = {}        # n_items[max_cloud][year] = number of STAC items
n_dates = {}        # n_dates[max_cloud][year] = number of different days
tiles_by_year = {}  # tiles_by_year[year]      = set of MGRS tiles (at the highest threshold)
baselines = {}      # baselines[year]          = set of processing baselines (at the highest threshold)
offsets = {}        # offsets[year]        = set of boa_offset_applied values (at the highest threshold)

for max_cloud in THRESHOLDS:
    n_items[max_cloud] = {}
    n_dates[max_cloud] = {}

    for year in range(FIRST_YEAR, LAST_YEAR + 1):
        items = s2_cat.search(
            collections=[S2_COLLECTION],
            intersects=aoi_geom,
            datetime=f"{year}-{SEASON_START}/{year}-{SEASON_END}",
            query={"eo:cloud_cover": {"lte": max_cloud}},
        ).item_collection()

        dates = set()
        tiles = set()
        year_baselines = set()
        year_offsets = set()                                                         
        for it in items:
            dates.add(it.datetime.date())
            tiles.add(str(it.properties.get("grid:code")))
            year_baselines.add(str(it.properties.get("s2:processing_baseline")))
            year_offsets.add(str(it.properties.get("earthsearch:boa_offset_applied")))  

        n_items[max_cloud][year] = len(items)
        n_dates[max_cloud][year] = len(dates)

        if (max_cloud == THRESHOLDS[-1]):
            tiles_by_year[year] = tiles
            baselines[year] = year_baselines
            offsets[year] = year_offsets                                            

        print("cloud <=", max_cloud, "| year", year, "|",
              len(items), "items |", len(dates), "dates | tiles:", sorted(tiles))

# ---------------- choose the lowest threshold that works for every year ----------------
chosen = -1
for max_cloud in THRESHOLDS:
    ok = True
    for year in range(FIRST_YEAR, LAST_YEAR + 1):
        if (n_dates[max_cloud][year] < MIN_DATES):
            ok = False
    if (ok):
        chosen = max_cloud
        break

if (chosen == -1):
    chosen = THRESHOLDS[-1]
    print("No threshold gives", MIN_DATES, "dates in every year -> using", chosen)
else:
    print("Chosen threshold:", chosen)

# ---------------- NEW: print baseline + offset per year ----------------
print("\nyear | baselines | offset_applied")
for year in range(FIRST_YEAR, LAST_YEAR + 1):
    print(year, "|", sorted(baselines[year]), "|", sorted(offsets[year]))

# ---------------- build rows for the CSV ----------------
rows = []
for year in range(FIRST_YEAR, LAST_YEAR + 1):
    row = {}
    row["sensor"] = "S2"
    row["year"] = year
    for max_cloud in THRESHOLDS:
        row[f"items_{max_cloud}"] = n_items[max_cloud][year]
        row[f"dates_{max_cloud}"] = n_dates[max_cloud][year]
    row["chosen_threshold"] = chosen
    row["tiles"] = str(sorted(tiles_by_year[year]))
    row["baselines"] = str(sorted(baselines[year]))
    row["offset_applied"] = str(sorted(offsets[year]))                               
    rows.append(row)

# ---------------- save ----------------
fieldnames = ["sensor", "year"]
for max_cloud in THRESHOLDS:
    fieldnames.append(f"items_{max_cloud}")
    fieldnames.append(f"dates_{max_cloud}")
fieldnames.append("chosen_threshold")
fieldnames.append("tiles")
fieldnames.append("baselines")
fieldnames.append("offset_applied")                                                  

with open("outputs/data_counts_s2.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)

print("saved outputs/data_counts_s2.csv")