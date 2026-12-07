# src/accuracy.py - accuracy + area estimates from the stratified validation sample (Stehman 2014 estimators)
import json
import sqlite3
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.contingency_tables import mcnemar

METHODS = ["dNBR_threshold", "RF_S2", "RF_S2S1"]
PIXEL_HA = 0.01
OUT_DIR = Path("outputs/validation")

# ---------------- STEP 1 labels + key + strata ----------------
con = sqlite3.connect("data/validation.gpkg")
lab = pd.read_sql("SELECT id, ref_loss, ref_year, confidence, note FROM validation", con)
con.close()
for c in ["ref_loss", "ref_year", "confidence"]:
    lab[c] = pd.to_numeric(lab[c].astype(str).str.strip(), errors="coerce").astype(int)   # "1 " -> 1

key = pd.read_csv(OUT_DIR / "validation_key.csv")
df = key.merge(lab, on="id")
with open(OUT_DIR / "strata.json") as f:
    st = json.load(f)
N_h = {int(h): st["stratum_pixels"][h] for h in st["stratum_pixels"]}       # pixels per stratum
N = sum(N_h.values())
area_total_ha = N * PIXEL_HA
print("points:", len(df), "| reference loss:", int(df["ref_loss"].sum()), "| forest area:", round(area_total_ha), "ha")


def stratified_mean(y):
    """Estimated population mean of y and its standard error."""
    est, var = 0.0, 0.0
    for h in N_h:
        yh = y[df["stratum"] == h]
        W = N_h[h] / N
        est += W * yh.mean()
        var += W ** 2 * yh.var(ddof=1) / len(yh)
    return est, np.sqrt(var)


def stratified_ratio(y, x):
    """Estimated ratio sum(y)/sum(x) and its standard error."""
    Y, _ = stratified_mean(y)
    X, _ = stratified_mean(x)
    R = Y / X
    var = 0.0
    for h in N_h:
        sel = df["stratum"] == h
        yh, xh = y[sel], x[sel]
        W = N_h[h] / N
        s_y, s_x = yh.var(ddof=1), xh.var(ddof=1)
        s_xy = np.cov(yh, xh, ddof=1)[0, 1]
        var += W ** 2 * (s_y + R ** 2 * s_x - 2 * R * s_xy) / len(yh)
    return R, np.sqrt(max(var, 0.0) / X ** 2)


ref = df["ref_loss"].values.astype(float)

# ---------------- STEP 2 area of loss (independent of the map) ----------------
p_loss, se_p = stratified_mean(ref)
area = p_loss * area_total_ha
area_ci = 1.96 * se_p * area_total_ha
print(f"\nestimated loss area 2018-2026: {area:.0f} ha  (95% CI ± {area_ci:.0f} ha)")

# ---------------- STEP 3 accuracy of each map ----------------
rows = []
for m in METHODS:
    mp = (df[m].values > 0).astype(float)
    both = mp * ref
    oa, oa_se = stratified_mean((mp == ref).astype(float))
    ua, ua_se = stratified_ratio(both, mp)          # user's accuracy  = precision
    pa, pa_se = stratified_ratio(both, ref)         # producer's accuracy = recall
    f1 = 2 * ua * pa / (ua + pa)
    mapped_ha = stratified_mean(mp)[0] * area_total_ha
    hit = (mp == 1) & (ref == 1)
    year_ok = float((df.loc[hit, m] == df.loc[hit, "ref_year"]).mean()) if hit.sum() else float("nan")
    rows.append({"method": m, "OA": oa, "OA_ci": 1.96 * oa_se, "UA_precision": ua, "UA_ci": 1.96 * ua_se,
                 "PA_recall": pa, "PA_ci": 1.96 * pa_se, "F1": f1, "mapped_area_ha": mapped_ha,
                 "year_agreement": year_ok})

res = pd.DataFrame(rows)
pd.set_option("display.width", 160)
print("\n", res.round(3).to_string(index=False))

# ---------------- STEP 4 McNemar on the validation points ----------------
tests = {}
for a, b in [("RF_S2", "RF_S2S1"), ("dNBR_threshold", "RF_S2")]:
    a_ok = (df[a].values > 0) == (ref == 1)
    b_ok = (df[b].values > 0) == (ref == 1)
    table = [[int(np.sum(a_ok & b_ok)), int(np.sum(a_ok & ~b_ok))],
             [int(np.sum(~a_ok & b_ok)), int(np.sum(~a_ok & ~b_ok))]]
    p = float(mcnemar(table, exact=True).pvalue)
    tests[f"{a} vs {b}"] = {"table": table, "p_exact": p}
    print(f"McNemar {a} vs {b}: {table}  p = {p:.4f}")

# ---------------- STEP 5 save ----------------
commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
res.to_csv(OUT_DIR / "accuracy.csv", index=False)
with open(OUT_DIR / "accuracy.json", "w") as f:
    json.dump({"n_points": int(len(df)), "reference_loss_points": int(ref.sum()),
               "forest_area_ha": area_total_ha,
               "estimated_loss_area_ha": area, "estimated_loss_area_ci95_ha": area_ci,
               "accuracy": rows, "mcnemar": tests, "git_commit": commit}, f, indent=2)
print("\nsaved to", OUT_DIR)
