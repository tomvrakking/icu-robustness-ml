"""Fill values for the `normal` imputation of LogisticModel (src.models.summary_models).

Value features of a variable (__last, window/history mean, min, max) are filled with a typical
normal adult value; __wdelta (change over the window) with 0. Every other feature, and
variables without a normal value (ventilator readings, weight, urine output, treatments...),
keep the training median. Counts are never missing; __since stays median + missing flag.
"""
from __future__ import annotations

import numpy as np

# Typical normal adult values in MIMIC-IV units. TO CONFIRM with the supervisors.
NORMAL_VALUES = {
    "heart_rate": 80, "sbp": 120, "dbp": 70, "map": 85, "resp_rate": 16, "spo2": 97,
    "temperature": 37.0, "gcs": 15, "gcs_verbal_unscorable": 0, "cvp": 8,
    "glucose_fingerstick": 110, "rass": 0,
    "lactate": 1.0, "ph": 7.40, "pco2": 40, "po2": 95, "base_excess": 0, "free_calcium": 1.2,
    "sao2": 97, "sodium": 140, "potassium": 4.0, "chloride": 102, "bicarbonate": 24,
    "anion_gap": 12, "bun": 15, "creatinine": 1.0, "glucose": 110, "magnesium": 2.0,
    "calcium": 9.5, "phosphate": 3.5, "bilirubin": 0.7, "ast": 25, "alt": 25, "alk_phos": 80,
    "albumin": 4.0, "ldh": 180, "ck": 100, "ck_mb": 3, "troponin_t": 0.01, "wbc": 7.5,
    "hemoglobin": 13.5, "hematocrit": 40, "platelets": 250, "rdw": 13, "mcv": 90,
    "neutrophils": 60, "lymphocytes": 30, "inr": 1.0, "pt": 12, "ptt": 30, "fibrinogen": 300,
}
VALUE_STATS = {"last", "wmean", "wmin", "wmax", "hmean", "hmin", "hmax"}


def fill_values(names, method: str = "normal") -> np.ndarray:
    """Fill value per feature name (NaN = use the training median)."""
    out = np.full(len(names), np.nan)
    if method != "normal":
        return out
    for i, n in enumerate(names):
        var, sep, stat = n.rpartition("__")
        if not sep:
            continue
        if stat == "wdelta":
            out[i] = 0.0
        elif stat in VALUE_STATS and var in NORMAL_VALUES:
            out[i] = NORMAL_VALUES[var]
    return out
