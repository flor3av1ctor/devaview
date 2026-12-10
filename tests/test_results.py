# tests/test_results.py - sanity checks on the final results
# run from project root:  pytest tests
import json
import sqlite3

import pandas as pd

ACC = "outputs/validation/accuracy.json"
GPKG = "data/validation.gpkg"


def load_results():
    # reads the final numbers saved by src/accuracy.py
    with open(ACC) as f:
        return json.load(f)


def load_labels():
    # reads my hand-made labels from QGIS (fields are TEXT -> convert to numbers)
    con = sqlite3.connect(GPKG)
    lab = pd.read_sql("SELECT id, ref_loss, ref_year FROM validation", con)
    con.close()
    for c in ["ref_loss", "ref_year"]:
        lab[c] = pd.to_numeric(lab[c].astype(str).str.strip(), errors="coerce")
    return lab


# TEST 1 - validation labels
# Checks: all 120 points have a label, ref_loss is only 0 or 1,
#         every loss point has a year 2018-2026, every stable point has year 0.
# Catches: empty (NULL) labels, typos, a loss without a year (e.g. the fid/id mix-up).
def test_labels_valid():
    lab = load_labels()
    assert len(lab) == 120
    assert lab["ref_loss"].isna().sum() == 0
    for i in range(len(lab)):
        loss = lab["ref_loss"][i]
        year = lab["ref_year"][i]
        assert loss in (0, 1)
        if loss == 1:
            assert 2018 <= year <= 2026
        else:
            assert year == 0


# TEST 2 - accuracy range
# Checks: OA, precision, recall, F1 and year agreement are real numbers between 0 and 1.
# Catches: NaN results (like the old UA_ci bug) or impossible values (> 1 or < 0).
def test_accuracy_in_range():
    r = load_results()
    for m in r["accuracy"]:
        for k in ["OA", "UA_precision", "PA_recall", "F1", "year_agreement"]:
            assert m[k] == m[k]          # NaN is the only value not equal to itself
            assert 0.0 <= m[k] <= 1.0


# TEST 3 - F1 formula
# Checks: saved F1 = 2 * precision * recall / (precision + recall) for each method.
# Catches: a wrong formula or mixed-up columns in accuracy.py.
def test_f1_formula():
    r = load_results()
    for m in r["accuracy"]:
        p = m["UA_precision"]
        rc = m["PA_recall"]
        assert abs(m["F1"] - 2 * p * rc / (p + rc)) < 1e-9


# TEST 4 - area estimate
# Checks: lost area is above 0 and below the total forest area,
#         and the 95% CI is smaller than the estimate itself.
# Catches: impossible area (negative / more than the forest) or a useless huge CI.
def test_area_estimate():
    r = load_results()
    area = r["estimated_loss_area_ha"]
    ci = r["estimated_loss_area_ci95_ha"]
    assert 0 < area < r["forest_area_ha"]
    assert 0 < ci < area


# TEST 5 - main finding of the paper
# Checks: threshold map shows LESS loss than the real estimate (under-mapping),
#         both RF maps show MORE loss than the real estimate (over-mapping).
# Catches: the main result changing silently after a code or label change.
def test_under_over_mapping():
    r = load_results()
    area = r["estimated_loss_area_ha"]
    mapped = {}
    for m in r["accuracy"]:
        mapped[m["method"]] = m["mapped_area_ha"]
    assert mapped["dNBR_threshold"] < area
    assert mapped["RF_S2"] > area
    assert mapped["RF_S2S1"] > area


# TEST 6 - McNemar tables
# Checks: each 2x2 McNemar table adds up to all 120 validation points.
# Catches: points lost when merging labels with the key (wrong id join).
def test_mcnemar_tables():
    r = load_results()
    for name in r["mcnemar"]:
        table = r["mcnemar"][name]["table"]
        total = table[0][0] + table[0][1] + table[1][0] + table[1][1]
        assert total == r["n_points"]