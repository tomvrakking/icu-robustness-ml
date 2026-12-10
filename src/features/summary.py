"""Summary features at each prediction time T, using only bins h < T.

Per variable: __last, __since, __w<stat> (last window_hours) and __h<stat> (since arrival).
NaN = never measured. With a hold, __last and __since are NaN once the value is older than it.
"""
from __future__ import annotations

from typing import Iterator, List, Optional

import numpy as np
import pandas as pd

WINDOW_STATS = ("mean", "min", "max", "count", "delta")
HISTORY_STATS = ("mean", "min", "max", "count")
TIME_FEATURES = ["icu_hour", "hours_since_arrival"]


def check_settings(s: dict) -> None:
    bad = (set(s["window_stats"]) - set(WINDOW_STATS)) | (set(s["history_stats"]) - set(HISTORY_STATS))
    if bad:
        raise ValueError(f"unknown feature statistics: {sorted(bad)}")
    w = s["window_hours"]
    if w is None and not s["full_history"]:
        raise ValueError("set window_hours and/or full_history: at least one is needed")
    if w is not None and w < 1:
        raise ValueError("window_hours must be at least 1")
    hold = s.get("lab_hold_hours")
    if hold is not None and hold < 0:
        raise ValueError("lab_hold_hours must be 0 (no hold) or more")


def _stats(s: dict) -> tuple:
    ws = list(s["window_stats"]) if s["window_hours"] is not None else []
    hs = list(s["history_stats"]) if s["full_history"] else []
    if not s["indicators"]:
        ws, hs = [x for x in ws if x != "count"], [x for x in hs if x != "count"]
    return ws, hs


def variable_feature_names(var: str, s: dict) -> List[str]:
    ws, hs = _stats(s)
    return ([f"{var}__last"] + ([f"{var}__since"] if s["indicators"] else [])
            + [f"{var}__w{x}" for x in ws] + [f"{var}__h{x}" for x in hs])


def feature_names(variables: list, s: dict) -> List[str]:
    return TIME_FEATURES + [n for v in variables for n in variable_feature_names(v, s)]


# Helpers below only look backward. `pos` is the row number within the stay.
def _shift(x: np.ndarray, pos: np.ndarray, k: int) -> np.ndarray:
    """Value k rows earlier in the same stay."""
    out = np.full(len(x), np.nan)
    if k < len(x):
        out[k:] = x[:len(x) - k]
    out[pos < k] = np.nan
    return out


def _window(x: np.ndarray, pos: np.ndarray, width: int, op) -> np.ndarray:
    """Applies op over the last `width` rows (doubling, so O(log width) passes)."""
    cur, n = x.astype(np.float64), 1
    while n < width:
        k = min(n, width - n)
        cur = op(_shift(cur, pos, k), cur)
        n += k
    return cur


def _earliest(older, newer):
    return np.where(np.isnan(older), newer, older)


def _cumulative(x: np.ndarray, pos: np.ndarray) -> np.ndarray:
    """Running sum within the stay."""
    c = np.cumsum(x)
    start = np.arange(len(x)) - pos
    return c - (c[start] - x[start])


def _running(values: pd.Series, stay: np.ndarray, how: str) -> np.ndarray:
    g = getattr(values.groupby(stay), how)()
    return g.groupby(stay).ffill().to_numpy()


def _variable_block(x: np.ndarray, stay: np.ndarray, pos: np.ndarray, rows: np.ndarray,
                    s: dict, hold: Optional[int] = None) -> np.ndarray:
    ws, hs = _stats(s)
    w = s["window_hours"]
    ok = ~np.isnan(x)
    filled = np.where(ok, x, 0.0)
    total, number = _cumulative(filled, pos), _cumulative(ok.astype(np.float64), pos)

    # last value and its age (the bin just before T is 1 h old)
    idx = np.where(ok, np.arange(len(x)), -1)
    last_i = np.maximum.accumulate(idx) if len(idx) else idx
    start = np.arange(len(x)) - pos
    has = last_i >= start
    last = np.where(has, x[np.maximum(last_i, 0)], np.nan)
    since = np.where(has, np.arange(len(x)) - last_i + 1.0, np.nan)
    last_seen = last
    limits = [a for a in (None if s["full_history"] else w, hold) if a]
    if limits:
        old = ~(since <= min(limits))
        last, since = np.where(old, np.nan, last), np.where(old, np.nan, since)

    cols = [last] + ([since] if s["indicators"] else [])
    if ws:
        n_w = number - np.nan_to_num(_shift(number, pos, w))
        lo, hi = _window(x, pos, w, np.fmin), _window(x, pos, w, np.fmax)
        for st in ws:
            if st == "mean":
                t_w = total - np.nan_to_num(_shift(total, pos, w))
                with np.errstate(invalid="ignore", divide="ignore"):
                    cols.append(np.clip(np.where(n_w > 0, t_w / n_w, np.nan), lo, hi))
            elif st == "delta":
                last_w = np.where(n_w > 0, last_seen, np.nan)
                cols.append(last_w - _window(x, pos, w, _earliest))
            else:
                cols.append({"min": lo, "max": hi, "count": n_w}[st])
    if hs:
        sx = pd.Series(x)
        for st in hs:
            if st == "mean":
                with np.errstate(invalid="ignore", divide="ignore"):
                    cols.append(np.where(number > 0, total / number, np.nan))
            elif st == "count":
                cols.append(number)
            else:
                cols.append(_running(sx, stay, f"cum{st}"))
    return np.column_stack([c[rows].astype(np.float32) for c in cols])


def prediction_rows(hourly: pd.DataFrame, keys: pd.DataFrame) -> tuple:
    """For each key (stay_id, pred_hour) of a sorted hourly table: the first row of its stay,
    the row of bin T-1, and the time features. Also the stay and row-in-stay of every row."""
    stay, hour = hourly["stay_id"].to_numpy(), hourly["hour"].to_numpy()
    new = np.r_[True, stay[1:] != stay[:-1]]
    first = np.flatnonzero(new)
    pos = np.arange(len(stay)) - first[np.cumsum(new) - 1]
    if not (hour == hour[first][np.cumsum(new) - 1] + pos).all():
        raise ValueError("hourly table must have one row per hour without gaps")
    # row of bin T-1
    start_row = pd.Series(first, index=stay[first])
    sid = keys["stay_id"].to_numpy()
    f = start_row.reindex(sid).to_numpy()
    if np.isnan(f.astype(float)).any():
        raise KeyError("a prediction belongs to a stay that is not in the hourly table")
    f = f.astype(np.int64)
    T = keys["pred_hour"].to_numpy().astype(np.int64)
    rows = f + (T - 1 - hour[f])
    if len(rows) and (rows.max() >= len(stay) or rows.min() < 0 or not (stay[rows] == sid).all()
                      or not (hour[rows] == T - 1).all()):
        raise ValueError("the hour before a prediction time is missing from the hourly table")
    return f, rows, np.column_stack([T, T - hour[f]]).astype(np.float32), stay, pos


def _chunk(hourly: pd.DataFrame, keys: pd.DataFrame, variables: list, s: dict,
           hold_hours: dict) -> np.ndarray:
    """Features for the rows of keys (stay_id, pred_hour)."""
    _, rows, time, stay, pos = prediction_rows(hourly, keys)
    blocks = [time]
    for v in variables:
        blocks.append(_variable_block(hourly[v].to_numpy(dtype=np.float64), stay, pos, rows, s,
                                      hold_hours.get(v)))
    return np.concatenate(blocks, axis=1)


def build_features(hourly: pd.DataFrame, keys: pd.DataFrame, variables: list, settings: dict,
                   static: Optional[np.ndarray] = None, chunk_stays: int = 2000,
                   hold_hours: Optional[dict] = None) -> np.ndarray:
    """Feature matrix, with the static columns appended at the end.

    hold_hours: {variable: hours} after which its last value is treated as missing.
    """
    check_settings(settings)
    names = feature_names(variables, settings)
    n_static = 0 if static is None else static.shape[1]
    X = np.empty((len(keys), len(names) + n_static), dtype=np.float32)
    if static is not None:
        X[:, len(names):] = static
    for hourly_part, where in _chunks(hourly, keys, chunk_stays):
        X[where, :len(names)] = _chunk(hourly_part, keys.iloc[where], variables, settings,
                                       hold_hours or {})
    return X


def _chunks(hourly, keys, chunk_stays) -> Iterator[tuple]:
    if not hourly["stay_id"].is_monotonic_increasing:
        hourly = hourly.sort_values(["stay_id", "hour"])
    stay = hourly["stay_id"].to_numpy()
    k = keys["stay_id"].to_numpy()
    ids = np.unique(k)
    for i in range(0, len(ids), chunk_stays):
        part = ids[i:i + chunk_stays]
        lo, hi = np.searchsorted(stay, part[0], "left"), np.searchsorted(stay, part[-1], "right")
        hp = hourly.iloc[lo:hi]
        hp = hp[hp["stay_id"].isin(part)].sort_values(["stay_id", "hour"])
        yield hp, np.flatnonzero((k >= part[0]) & (k <= part[-1]))


class StaticEncoder:
    """One-hot encodes categorical static inputs (categories from the training stays)."""

    def fit(self, static: pd.DataFrame) -> StaticEncoder:
        cols = [c for c in static.columns if c != "stay_id"]
        self.numeric = [c for c in cols if pd.api.types.is_numeric_dtype(static[c])]
        self.categories = {c: sorted(static[c].dropna().unique()) for c in cols if c not in self.numeric}
        self.names = self.numeric + [f"{c}={v}" for c, vs in self.categories.items() for v in vs]
        return self

    def transform(self, static: pd.DataFrame, stay_ids) -> np.ndarray:
        st = static.set_index("stay_id")
        cols = [st[c].to_numpy(dtype=np.float32) for c in self.numeric]
        cols += [(st[c] == v).to_numpy(dtype=np.float32) for c, vs in self.categories.items() for v in vs]
        table = np.column_stack(cols)
        i = st.index.get_indexer(stay_ids)
        if (i < 0).any():
            raise KeyError("stay without static inputs")
        return table[i]
