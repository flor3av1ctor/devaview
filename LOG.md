#DevaView log


##30 Nov
- Did: repo + GitHub, S2 STAC counts, renamed search.py => search_s2.py
- Surprised: S2 processing baselines are mixed within the same year (00.01, 02.xx, 05.00)
- First tomorrow: finish search_s1.py



##1-2 Dec
- Did: fixed AOI/demo tile coordinates; S1 orbit -> ascending 102; S1 + S2 composites 2017–2026;
  forest mask (WorldCover 2020); demo tile had almost no forest loss -> scan chose 10x10 km study tile;
  ~417 ha candidate loss (dNBR < -0.3, patches >= 0.1 ha)
- Surprised: most "loss" on the demo tile was hay meadows being mowed
- First tomorrow: QGIS + training polygons


##3-5 Dec
- Did: QGIS project (devaview.qgz); drew 131 training polygons in data/training.gpkg
  (69 loss with year, 62 stable); features.py -> train_rf.py with spatial CV (1 km blocks)
- Surprised: first CV gave F1 = 1.0 -> circular training (polygons drawn only on what the threshold found);
  fixed by adding hard examples (15 cuts the threshold missed, 2 false alarms)
- First tomorrow: predict maps + validation sample


##6 Dec
- Did: predict.py -> 3 loss-year maps (threshold 415 ha, RF_S2 950 ha, RF_S2S1 946 ha);
  stratified sample of 120 points (3 strata); labelled all points blind in QGIS
- Surprised: RF_S2 and RF_S2S1 maps are almost identical -> S1 adds nothing
- First tomorrow: accuracy + figures


##7 Dec
- Did: label QA (triage_qgis.py, NBR vs label) -> 6 corrections; fixed fid/id mix-up in QGIS;
  fixed NaN in UA confidence interval; final accuracy.py; figures.py (6 figures)
- Result: loss 2018–2026 = 603 ± 117 ha (6.6% of forest); threshold under-maps (460 ha),
  RF over-maps (~950 ha); S2 vs S2+S1 McNemar p = 1.0; S1 permutation importance ~0
- Surprised: pixel counting gives a wrong area in both directions -> stratified estimate needed


##8-10 Dec
- Did: tests/test_results.py (6 sanity checks, pytest); README.md; paper writing
- First tomorrow: final read-through, submit paper (11 Dec)