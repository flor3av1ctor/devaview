import json
import csv
import planetary_computer
from pystac_client import Client

from config import (AOI_PATH,FIRST_YEAR,LAST_YEAR,SEASON_START,SEASON_END,
                    S1_CATALOG,S1_COLLECTION,MIN_DATES)

with open(AOI_PATH) as f:
    aoi = json.load(f)

aoi_geom = aoi["features"][0]["geometry"]

s1_cat = Client.open(S1_CATALOG,modifier=planetary_computer.sign_inplace)

n_items = {}          # n_items[year]          = number of STAC items
n_dates = {}          # n_dates[year]          = number of different days (all orbits)
orbit_dates = {}      # orbit_dates[orbit][year] = number of different days for that orbit
platforms = {}        # platforms[year]        = set of satellites (sentinel-1a, -1b, -1c...)
orbits_by_year = {}   # orbits_by_year[year]   = set of orbits seen that year

for year in range(FIRST_YEAR, LAST_YEAR + 1):
    items = s1_cat.search(
        collections=[S1_COLLECTION],
        intersects=aoi_geom,
        datetime=f"{year}-{SEASON_START}/{year}-{SEASON_END}",
    ).item_collection()        # no cloud filter: radar sees through clouds


    dates = set()
    year_platforms = set()
    year_orbits = {}                                      # year_orbits[orbit] = set of dates
    for it in items:
        d = it.datetime.date()
        dates.add(d)
        year_platforms.add(str(it.properties.get("platform")))

        orbit = (str(it.properties.get("sat:orbit_state")),
                 str(it.properties.get("sat:relative_orbit")))
        if (orbit not in year_orbits):
            year_orbits[orbit] = set()
        year_orbits[orbit].add(d)

    n_items[year] = len(items)
    n_dates[year] = len(dates)
    platforms[year] = year_platforms
    orbits_by_year[year] = set(year_orbits.keys())

    for orbit in year_orbits:
        if (orbit not in orbit_dates):
            orbit_dates[orbit] = {}
        orbit_dates[orbit][year] = len(year_orbits[orbit])

    print("year", year, "|", len(items), "items |", len(dates), "dates |",
          "platforms:", sorted(year_platforms))

# ---------------- dates per orbit per year ----------------
print("\norbit | dates per year")
for orbit in sorted(orbit_dates.keys()):
    line = []
    for year in range(FIRST_YEAR, LAST_YEAR + 1):
        line.append(orbit_dates[orbit].get(year, 0))
    print(orbit, "|", line)

# ---------------- choose the orbit whose weakest year is strongest ----------------
chosen = None
best_worst = -1
for orbit in orbit_dates:
    worst = 10**9
    for year in range(FIRST_YEAR, LAST_YEAR + 1):
        n = orbit_dates[orbit].get(year, 0)              # 0 if the orbit is missing that year
        if (n < worst):
            worst = n
    if (worst > best_worst):
        best_worst = worst
        chosen = orbit

print("\nChosen orbit:", chosen, "| weakest year:", best_worst, "dates")
if (best_worst < MIN_DATES):
    print("Warning: chosen orbit has fewer than", MIN_DATES, "dates in its weakest year")

# ---------------- build rows for the CSV ----------------
rows = []
for year in range(FIRST_YEAR, LAST_YEAR + 1):
    row = {}
    row["sensor"] = "S1"
    row["year"] = year
    row["items"] = n_items[year]
    row["dates"] = n_dates[year]
    row["platforms"] = str(sorted(platforms[year]))
    row["chosen_orbit"] = f"{chosen[0]} {chosen[1]}"
    row["chosen_orbit_dates"] = orbit_dates[chosen].get(year, 0)
    row["orbits"] = str(sorted(orbits_by_year[year]))
    rows.append(row)

# ---------------- save ----------------
fieldnames = ["sensor", "year", "items", "dates", "platforms",
              "chosen_orbit", "chosen_orbit_dates", "orbits"]

with open("outputs/data_counts_s1.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)

print("saved outputs/data_counts_s1.csv")
