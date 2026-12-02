"""Keep values visible in the hourly grid for a few hours after they are measured.

Applied on the model side, after any corruption, so a removed value also disappears from
the hours after it. Set by `grid_lab_hold_hours` (off by default). The summary features read
the real measurements instead and have their own limit, `lab_hold_hours`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def hold_values(hourly: pd.DataFrame, hold_hours: dict) -> pd.DataFrame:
    """Copy of `hourly` where each variable in `hold_hours` keeps its last value for that many
    hours (the measured hour included). Only forward, within a stay; 0 = no limit."""
    out = hourly.sort_values(["stay_id", "hour"]).reset_index(drop=True)
    stay, hour = out["stay_id"].to_numpy(), out["hour"].to_numpy()
    start = np.flatnonzero(np.r_[True, stay[1:] != stay[:-1]])
    first_row = np.repeat(start, np.diff(np.r_[start, len(stay)]))
    for v, hours in hold_hours.items():
        if hours is None or hours < 0:
            raise ValueError(f"hold for {v} must be 0 (no limit) or more")
        x = out[v].to_numpy(dtype=np.float64)
        idx = np.where(~np.isnan(x), np.arange(len(x)), -1)
        last = np.maximum.accumulate(idx) if len(idx) else idx
        keep = last >= first_row
        if hours:
            keep &= hour - hour[np.maximum(last, 0)] < hours
        out[v] = np.where(keep, x[np.maximum(last, 0)], np.nan).astype(out[v].dtype)
    return out


def lab_hold(variables: list, labs: list, hours) -> dict:
    """{lab: hours} for the labs among `variables` (empty if hours is None)."""
    return {v: hours for v in labs if v in variables} if hours is not None else {}
