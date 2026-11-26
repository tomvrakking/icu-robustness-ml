"""Hourly prediction times and labels.

A prediction is made at every integer hour T with
    first_prediction_hour <= T < los_hours   (and T <= max_prediction_hour if set).
Inputs are the hourly bins h < T. For each outcome and horizon H:

    <outcome>_<H>h = 1    if the event happens in (T, T+H]
                     0    if not
                     NaN  if the event already happened at or before T
                          (no longer at risk -> left out for that task)

If the stay ends before T+H without the event, the label is 0. In-hospital death after
ICU discharge counts for mortality only within `max_hours_after_discharge` of discharge
(configs/data.yaml); later deaths count as survival.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import DataConfig


def event_label(event_hour: np.ndarray, t: np.ndarray, horizon: float) -> np.ndarray:
    lab = ((event_hour > t) & (event_hour <= t + horizon)).astype(np.float32)
    lab[event_hour <= t] = np.nan
    return lab


def build_labels(stays: pd.DataFrame, cfg: DataConfig) -> pd.DataFrame:
    """One row per (stay_id, pred_hour), one column per outcome x horizon."""
    first_T = cfg.timing["first_prediction_hour"]
    max_T = cfg.timing.get("max_prediction_hour")
    last_T = np.ceil(stays["los_hours"].to_numpy(dtype=float)).astype(np.int64) - 1
    if max_T is not None:
        last_T = np.minimum(last_T, max_T)
    n_pred = np.maximum(last_T - first_T + 1, 0)

    rep = stays.iloc[np.repeat(np.arange(len(stays)), n_pred)]
    t = (np.concatenate([np.arange(first_T, first_T + n) for n in n_pred])
         if len(n_pred) else np.array([])).astype(np.float64)

    out = pd.DataFrame({"stay_id": rep["stay_id"].to_numpy(), "pred_hour": t.astype(np.int32)})
    for name, spec in cfg.outcomes.items():
        ev = rep[f"{name}_event_hour"].to_numpy(dtype=float)  # NaN = never -> comparisons False
        for h in spec["horizons"]:
            out[f"{name}_{h}h"] = event_label(ev, t, h)
    assert (t < rep["los_hours"].to_numpy()).all(), "prediction time outside the ICU stay"
    return out
