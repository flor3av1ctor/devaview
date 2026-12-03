import json
import numpy as np
import rioxarray
from pathlib import Path

from config import FIRST_YEAR, LAST_YEAR, DROP

                         

# ---------------- STEP 1 read NBR of every year + forest mask ----------------
mask = rioxarray.open_rasterio("outputs/mask/forest_mask.tif").squeeze()
forest = mask.values == 1

nbr = {}
for year in range(FIRST_YEAR, LAST_YEAR + 1):
    nbr[year] = rioxarray.open_rasterio(f"outputs/s2/{year}_nbr.tif").squeeze().values

# ---------------- STEP 2 year of the first strong drop + strongest drop ----------------
first_year = np.zeros(forest.shape, dtype="int16")       # 0 = no strong drop
max_drop = np.zeros(forest.shape, dtype="float32")

for year in range(FIRST_YEAR + 1, LAST_YEAR + 1):
    d = nbr[year] - nbr[year - 1]
    d = np.where(np.isnan(d), 0, d)
    new = (d < DROP) & forest & (first_year == 0)
    first_year[new] = year
    max_drop = np.minimum(max_drop, np.where(forest, d, 0))

for year in range(FIRST_YEAR + 1, LAST_YEAR + 1):
    print(year, "|", int((first_year == year).sum()), "pixels")

# ---------------- STEP 3 save as GeoTIFFs (same grid as the mask) ----------------
out_dir = Path("outputs/candidates")
out_dir.mkdir(parents=True, exist_ok=True)

fy = mask.copy(data=first_year)
fy.rio.write_nodata(0).rio.to_raster(out_dir / "first_drop_year.tif")
md = mask.copy(data=max_drop)
md.rio.to_raster(out_dir / "max_drop.tif")

print("saved to", out_dir)
