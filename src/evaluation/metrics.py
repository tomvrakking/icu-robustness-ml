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


def evaluate(y, p, patients, n_bootstrap: int = 500, seed: int = 0) -> dict:
    """Metrics with 95 % CI; whole patients are resampled, with all their rows.

    The same seed and patients give the same resamples for every model (paired comparisons).
    A CI is left empty (NaN) if over 5 % of the resamples had no events."""
    ranked = _Ranked(y, p)
    out = dict(ranked())
    ids, code = np.unique(np.asarray(patients), return_inverse=True)
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(n_bootstrap):
        counts = np.bincount(rng.integers(0, len(ids), len(ids)), minlength=len(ids))
        boot.append(ranked(counts[code]))
    boot = pd.DataFrame(boot, columns=METRICS)
    for m in METRICS:
        ok = boot[m].dropna()
        enough = n_bootstrap > 0 and len(ok) >= 0.95 * n_bootstrap
        out[f"{m}_lo"], out[f"{m}_hi"] = (np.percentile(ok, [2.5, 97.5]) if enough
                                          else (np.nan, np.nan))
    y = np.asarray(y)
    out.update(rows=len(y), patients=len(ids), event_rate=float(y.mean()),
               patients_with_event=int(len(np.unique(code[y == 1]))),
               mean_prediction=float(np.mean(p)))
    return out


def reliability(y, p, bins: int = 10) -> pd.DataFrame:
    """Predicted vs observed risk in equally filled bins."""
    d = pd.DataFrame({"y": np.asarray(y, float), "p": np.asarray(p, float)})
    d["bin"] = pd.qcut(d["p"], bins, labels=False, duplicates="drop")
    return d.groupby("bin").agg(predicted=("p", "mean"), observed=("y", "mean"),
                                rows=("y", "size")).reset_index()
