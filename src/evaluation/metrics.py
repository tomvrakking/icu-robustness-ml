"""AUROC, AUPRC, Brier score, reliability table and patient-level bootstrap."""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

METRICS = ("auroc", "auprc", "brier")


class _Ranked:
    """Scores sorted once, so that each bootstrap sample only needs running sums."""

    def __init__(self, y, p):
        y, p = np.asarray(y, float), np.asarray(p, float)
        self.order = np.argsort(-p, kind="stable")
        self.y, self.p = y[self.order], p[self.order]
        self.ends = np.flatnonzero(np.r_[self.p[1:] != self.p[:-1], True])  # ties count together

    def __call__(self, weight: Optional[np.ndarray] = None) -> dict:
        w = np.ones(len(self.y)) if weight is None else weight[self.order].astype(float)
        tp = np.cumsum(w * self.y)[self.ends]
        fp = np.cumsum(w * (1 - self.y))[self.ends]
        P, N = tp[-1], fp[-1]
        out = {"brier": float((w * (self.p - self.y) ** 2).sum() / w.sum()),
               "auroc": np.nan, "auprc": np.nan}
        if P > 0:
            precision = tp / np.maximum(tp + fp, 1e-12)
            out["auprc"] = float((np.diff(np.r_[0, tp]) * precision).sum() / P)
            if N > 0:
                tpr, fpr = np.r_[0, tp / P], np.r_[0, fp / N]
                out["auroc"] = float((np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2).sum())
        return out


def point_metrics(y, p) -> dict:
    return _Ranked(y, p)()


def bootstrap_weights(patients, n_bootstrap: int, seed: int = 0):
    """Row weights of each patient-level resample (a patient drawn k times counts k times).
    The same seed and patients give the same resamples (paired comparisons)."""
    ids, code = np.unique(np.asarray(patients), return_inverse=True)
    rng = np.random.default_rng(seed)
    for _ in range(n_bootstrap):
        yield np.bincount(rng.integers(0, len(ids), len(ids)), minlength=len(ids))[code]


def evaluate(y, p, patients, n_bootstrap: int = 500, seed: int = 0, weight=None) -> dict:
    """Metrics with 95 % CI; whole patients are resampled, with all their rows.

    weight = row weights (e.g. 1 / hours of the stay, so every stay counts the same); the
    metrics without weights are added as <metric>_unweighted (point values only).
    The same seed and patients give the same resamples for every model (paired comparisons).
    A CI is left empty (NaN) if over 5 % of the resamples had no events."""
    ranked = _Ranked(y, p)
    w = None if weight is None else np.asarray(weight, float)
    out = dict(ranked(w))
    boot = [ranked(c if w is None else c * w) for c in bootstrap_weights(patients, n_bootstrap, seed)]
    boot = pd.DataFrame(boot, columns=METRICS)
    for m in METRICS:
        ok = boot[m].dropna()
        enough = n_bootstrap > 0 and len(ok) >= 0.95 * n_bootstrap
        out[f"{m}_lo"], out[f"{m}_hi"] = (np.percentile(ok, [2.5, 97.5]) if enough
                                          else (np.nan, np.nan))
    if w is not None:
        out.update({f"{m}_unweighted": v for m, v in ranked().items()})
    y, patients = np.asarray(y), np.asarray(patients)
    ww = np.ones(len(y)) if w is None else w
    out.update(rows=len(y), patients=len(np.unique(patients)), event_rate=float(y.mean()),
               event_rate_weighted=float((ww * y).sum() / ww.sum()) if len(y) else np.nan,
               patients_with_event=int(len(np.unique(patients[y == 1]))),
               mean_prediction=float((ww * np.asarray(p)).sum() / ww.sum()) if len(y) else np.nan)
    return out


def reliability(y, p, bins: int = 10, weight=None) -> pd.DataFrame:
    """Predicted vs observed risk (weighted means) in bins holding equal numbers of rows."""
    d = pd.DataFrame({"y": np.asarray(y, float), "p": np.asarray(p, float),
                      "w": 1.0 if weight is None else np.asarray(weight, float)})
    d["bin"] = pd.qcut(d["p"], bins, labels=False, duplicates="drop")
    d["wy"], d["wp"] = d["w"] * d["y"], d["w"] * d["p"]
    g = d.groupby("bin").agg(wp=("wp", "sum"), wy=("wy", "sum"), weight=("w", "sum"),
                             rows=("y", "size"))
    return pd.DataFrame({"predicted": g["wp"] / g["weight"], "observed": g["wy"] / g["weight"],
                         "rows": g["rows"], "weight": g["weight"]}).reset_index()
