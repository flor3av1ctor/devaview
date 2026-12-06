import csv
import math
import rasterio

NBR_DIR = r"C:\Facultate\ROSPIN\devaview\outputs\s2"
POINTS_CSV = r"C:\Facultate\ROSPIN\devaview\data\validation_points.csv"
OUT_CSV = r"C:\Facultate\ROSPIN\devaview\outputs\validation\nbr_series.csv"
YEARS = list(range(2017, 2027))

with open(POINTS_CSV) as f:
    points = list(csv.DictReader(f))
coords = [(float(p["x"]), float(p["y"])) for p in points]   # EPSG:32634, same as rasters

series = {p["id"]: {} for p in points}
for year in YEARS:
    with rasterio.open(f"{NBR_DIR}\\{year}_nbr.tif") as src:
        for p, v in zip(points, src.sample(coords)):
            series[p["id"]][year] = round(float(v[0]), 3)


def suggest_label(vals):
    """Suggested label from the NBR series. A hint only: check every point."""
    if any(math.isnan(v) for v in vals):
        return "check", None, None
    drops = [vals[i - 1] - vals[i] for i in range(1, len(vals))]
    i = max(range(len(drops)), key=lambda k: drops[k])     # biggest year-to-year drop
    drop, before, low = drops[i], vals[i], vals[i + 1]
    after = vals[i + 2] if i + 2 < len(vals) else None
    year = YEARS[i + 1]

    if drop < 0.15:                                  # case 1: stable
        return "0 0 3", drop, year
    if after is None:                                # drop in the last year (2026)
        return ("1 2026 2" if drop >= 0.3 and low < 0.35 else "0 0 1"), drop, year
    if after >= before - 0.1:                        # case 4: back up the next year
        return "0 0 2", drop, year
    if low < 0.45:                                   # case 2: drop that stays low / regrows slowly
        return f"1 {year} 2", drop, year
    return "0 0 1", drop, year                       # case 5: small persistent decline


rows = []
for pid, s in series.items():
    vals = [s[y] for y in YEARS]
    label, drop, year = suggest_label(vals)
    rows.append({"id": pid, "suggest": label,
                 **{f"nbr_{y}": s[y] for y in YEARS},
                 "max_drop": None if drop is None else round(drop, 3),
                 "drop_year": year})

rows.sort(key=lambda r: r["suggest"])
with open(OUT_CSV, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader()
    w.writerows(rows)

counts = {}
for r in rows:
    counts[r["suggest"]] = counts.get(r["suggest"], 0) + 1
print(counts)
print("saved", OUT_CSV)