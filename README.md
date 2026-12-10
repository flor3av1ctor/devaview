# DevaView: forest loss in Poiana Ruscă (Hunedoara), 2018–2026

ROSPIN Satellite Data Processing Masterclass 2026 · Scientific Research track · Team DevaView (Florea Victor-David)

## Question
Does adding Sentinel-1 radar to Sentinel-2 improve Random Forest mapping of forest loss?

## Study area
10 × 10 km tile on the Hunedoara side of Poiana Ruscă (22.50–22.63 E, 45.64–45.73 N),
9,157 ha of forest (ESA WorldCover 2020). Grid: EPSG:32634, 10 m.

## Data
- Sentinel-2 L2A (Earth Search STAC): summer composites (1 Jun – 15 Sep), median NBR/NDVI, SCL cloud mask
- Sentinel-1 RTC (Planetary Computer): ascending orbit 102, VV, VH, VH/VV in dB
- ESA WorldCover 2020: forest mask

## Methods compared
1. dNBR threshold (dNBR < -0.3, patches ≥ 0.1 ha)
2. Random Forest, Sentinel-2 features
3. Random Forest, Sentinel-2 + Sentinel-1 features

Accuracy and area from 120 stratified random points labelled blind (Olofsson et al. 2014 estimators).

## Results
| Method | Precision | Recall | F1 | Mapped area (ha) |
|---|---|---|---|---|
| dNBR threshold | 1.00 | 0.76 | 0.87 | 460 |
| RF S2 | 0.63 | 1.00 | 0.78 | 952 |
| RF S2+S1 | 0.64 | 1.00 | 0.78 | 936 |

- **Estimated forest loss 2018–2026: 603 ± 117 ha (95% CI), 6.6% of forest**
- S2 vs S2+S1: no difference (McNemar p = 1.0); Sentinel-1 features have ~0 importance
- Threshold under-maps, RF over-maps; year of loss correct in 97–100% of hits

## Install
```
conda env create -f environment.yml
conda activate devaview
```

## Run (from the project root, in this order)
| Step | Script | Output |
|---|---|---|
| 1. Data availability | `search_s2.py`, `search_s1.py` | outputs/data_counts_*.csv |
| 2. Forest + study tile | `forest_mask.py`, `scan_aoi.py` | outputs/mask, outputs/scan |
| 3. Yearly composites | `s2_composite.py`, `s1_composite.py` | outputs/s2, outputs/s1 |
| 4. Loss candidates | `loss_candidates.py`, `weak_candidates.py` | outputs/candidates |
| 5. Training (manual) | draw polygons in QGIS | data/training.gpkg |
| 6. Model + maps | `features.py`, `train_rf.py`, `predict.py` | outputs/models, outputs/maps |
| 7. Validation | `sample_validation.py`, then label in QGIS, `triage_qgis.py` | data/validation.gpkg |
| 8. Accuracy + figures | `accuracy.py`, `figures.py` | outputs/validation, outputs/figures |
| 9. Tests | `pytest tests` | 6 passed |

Run each script as `python src/<script>.py`.
Settings (years, season, cloud limit, orbit, CRS) are in `src/config.py`.
GeoTIFFs are not in the repo (.gitignore); rerun steps 1–4 to rebuild them.

## Repo
- `src/` code · `data/` AOI, study tile, training + validation labels · `outputs/` results
- `tests/` result checks · `devaview.qgz` QGIS project · `LOG.md` daily log