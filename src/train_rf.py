# src/train_rf.py - compare dNBR threshold, RF on S2 only, RF on S2+S1 (spatial cross-validation)
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import precision_score, recall_score, f1_score
from sklearn.inspection import permutation_importance
from statsmodels.stats.contingency_tables import mcnemar

FEATURES_PATH = "outputs/features.csv"
OUT_DIR = Path("outputs/models")
N_FOLDS = 5
SEED = 42

S2_COLS = ["nbr_prev", "nbr_cur", "dnbr", "ndvi_prev", "ndvi_cur", "dndvi"]
S1_COLS = ["vh_prev", "vh_cur", "dvh", "vv_prev", "vv_cur", "dvv", "ratio_prev", "ratio_cur", "dratio"]
MODELS = {"RF_S2": S2_COLS, "RF_S2S1": S2_COLS + S1_COLS}
DNBR_THRESHOLD = -0.3          # the simple baseline


def new_rf():
    return RandomForestClassifier(n_estimators=500, min_samples_leaf=3, max_features="sqrt",
                                  class_weight="balanced_subsample", n_jobs=-1, random_state=SEED)


def best_threshold(y, proba):
    """Probability cut-off that gives the highest F1 for the loss class."""
    best_t, best_f1 = 0.5, -1
    for t in np.arange(0.05, 0.96, 0.05):
        f1 = f1_score(y, proba >= t, zero_division=0)
        if (f1 > best_f1):
            best_t, best_f1 = float(t), f1
    return best_t


def scores(y, pred):
    return {"precision": round(precision_score(y, pred, zero_division=0), 3),
            "recall": round(recall_score(y, pred, zero_division=0), 3),
            "f1": round(f1_score(y, pred, zero_division=0), 3)}


# ---------------- STEP 1 data ----------------
df = pd.read_csv(FEATURES_PATH)
y = df["label"].values
groups = df["block"].values
print("rows:", len(df), "| loss:", int(y.sum()), "| blocks:", len(set(groups)))

# ---------------- STEP 2 spatial cross-validation (out-of-fold predictions) ----------------
cv = GroupKFold(n_splits=N_FOLDS)
oof = {}                        # oof[model] = probability of loss for every row, predicted by a model that never saw its block
for name in MODELS:
    cols = MODELS[name]
    proba = np.zeros(len(df))
    for train_idx, test_idx in cv.split(df, y, groups):
        rf = new_rf()
        rf.fit(df.iloc[train_idx][cols], y[train_idx])
        proba[test_idx] = rf.predict_proba(df.iloc[test_idx][cols])[:, 1]
    oof[name] = proba
    print(name, "done")

# ---------------- STEP 3 compare ----------------
results = {}
preds = {}
preds["dNBR_threshold"] = (df["dnbr"].values < DNBR_THRESHOLD)
results["dNBR_threshold"] = scores(y, preds["dNBR_threshold"])
results["dNBR_threshold"]["threshold"] = DNBR_THRESHOLD

thresholds = {}
for name in MODELS:
    t = best_threshold(y, oof[name])
    thresholds[name] = t
    preds[name] = oof[name] >= t
    results[name] = scores(y, preds[name])
    results[name]["threshold"] = round(t, 2)

print("\nmodel            precision  recall   F1   threshold")
for name in results:
    r = results[name]
    print(f"{name:16s} {r['precision']:8.3f} {r['recall']:7.3f} {r['f1']:6.3f}   {r['threshold']}")

# McNemar: do RF_S2 and RF_S2S1 make significantly different errors on the same rows?
a_ok = preds["RF_S2"] == y
b_ok = preds["RF_S2S1"] == y
table = [[int(np.sum(a_ok & b_ok)), int(np.sum(a_ok & ~b_ok))],
         [int(np.sum(~a_ok & b_ok)), int(np.sum(~a_ok & ~b_ok))]]
mc = mcnemar(table, exact=False, correction=True)
print("\nMcNemar RF_S2 vs RF_S2S1 (cross-validation rows):", table, "p =", round(float(mc.pvalue), 4))
print("(the final McNemar test is done later on the independent validation sample)")

# ---------------- STEP 4 final models on all data + permutation importance ----------------
OUT_DIR.mkdir(parents=True, exist_ok=True)
for name in MODELS:
    rf = new_rf()
    rf.fit(df[MODELS[name]], y)
    joblib.dump(rf, OUT_DIR / f"{name}.joblib")

# importance measured on held-out rows (last fold), so it is not inflated
train_idx, test_idx = list(cv.split(df, y, groups))[-1]
rf = new_rf()
rf.fit(df.iloc[train_idx][MODELS["RF_S2S1"]], y[train_idx])
imp = permutation_importance(rf, df.iloc[test_idx][MODELS["RF_S2S1"]], y[test_idx],
                             scoring="f1", n_repeats=10, random_state=SEED, n_jobs=-1)
importance = pd.DataFrame({"feature": MODELS["RF_S2S1"],
                           "importance": imp.importances_mean,
                           "std": imp.importances_std}).sort_values("importance", ascending=False)
print("\npermutation importance (RF_S2S1, drop in F1 when a feature is shuffled):")
print(importance.to_string(index=False))

# ---------------- STEP 5 save ----------------
commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
summary = {"cv": f"GroupKFold({N_FOLDS}) on 1 km blocks", "rows": int(len(df)), "loss_rows": int(y.sum()),
           "results": results, "thresholds": thresholds,
           "mcnemar_cv": {"table": table, "p": float(mc.pvalue)},
           "features": MODELS, "git_commit": commit}
with open(OUT_DIR / "cv_results.json", "w") as f:
    json.dump(summary, f, indent=2)
importance.to_csv(OUT_DIR / "permutation_importance.csv", index=False)
print("\nsaved to", OUT_DIR)
