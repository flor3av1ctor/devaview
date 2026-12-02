import json
import planetary_computer
from pystac_client import Client
from shapely.geometry import shape

from config import (DEMO_TILE_PATH, SEASON_START, SEASON_END,
                    S1_CATALOG, S1_COLLECTION, S1_ORBIT)

# ---------------- area ----------------
with open(DEMO_TILE_PATH) as f:
    gj = json.load(f)
geom = gj["features"][0]["geometry"]
bbox = shape(geom).bounds            # (west, south, east, north)
print("bbox:", bbox)

# ---------------- search one summer ----------------
year = 2021
cat = Client.open(S1_CATALOG, modifier=planetary_computer.sign_inplace)
items = cat.search(
    collections=[S1_COLLECTION],
    intersects=geom,
    datetime=f"{year}-{SEASON_START}/{year}-{SEASON_END}",
).item_collection()

# ---------------- keep only our orbit ----------------
chosen = []
for it in items:
    orbit = (str(it.properties.get("sat:orbit_state")),
             str(it.properties.get("sat:relative_orbit")))
    if (orbit == S1_ORBIT):
        chosen.append(it)

print(year, "| all scenes:", len(items), "| orbit", S1_ORBIT, ":", len(chosen))
for it in chosen:
    print("  ", it.datetime.date(), it.properties.get("platform"))