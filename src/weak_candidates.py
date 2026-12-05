# src/weak_candidates.py - forest pixels with a MODERATE NBR drop (-0.3 .. -0.15) that the threshold missed
# -> places to look for real cuts the simple rule does not catch (hard training examples)
import numpy as np
import rioxarray
from scipy import ndimage
from pathlib import Path

from config import FIRST_YEAR, LAST_YEAR

STRONG = -0.3
WEAK = -0.15
MIN_PX = 10                            # keep only patches of >= 0.1 ha

with rioxarray.open_rasterio("outputs/mask/forest_mask.tif") as src:
    mask = src.squeeze().load()
forest = mask.values == 1

with rioxarray.open_rasterio("outputs/candidates/first_drop_year.tif") as src:
    strong_year = src.squeeze().values

nbr = {}
for year in range(FIRST_YEAR, LAST_YEAR + 1):
    with rioxarray.open_rasterio(f"outputs/s2/{year}_nbr.tif") as src:
        nbr[year] = src.squeeze().values

weak_year = np.zeros(forest.shape, dtype="int16")
for year in range(FIRST_YEAR + 1, LAST_YEAR + 1):
    d = np.nan_to_num(nbr[year] - nbr[year - 1], nan=0)
    new = (d < WEAK) & (d >= STRONG) & forest & (strong_year == 0) & (weak_year == 0)
    weak_year[new] = year

# remove specks: keep connected patches of at least MIN_PX pixels
lab, n = ndimage.label(weak_year > 0, structure=np.ones((3, 3)))
sizes = ndimage.sum(weak_year > 0, lab, range(1, n + 1))
small = np.isin(lab, np.nonzero(sizes < MIN_PX)[0] + 1)
weak_year[small] = 0

for year in range(FIRST_YEAR + 1, LAST_YEAR + 1):
    print(year, "|", int((weak_year == year).sum()), "pixels")

out_dir = Path("outputs/candidates")
out = mask.copy(data=weak_year)
out.rio.write_nodata(0).rio.to_raster(out_dir / "weak_drop_year.tif")
print("saved", out_dir / "weak_drop_year.tif")
