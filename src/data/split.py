"""Patient-level train / val / test split (all stays of a patient in the same group)."""
from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd


def _assign(patients: np.ndarray, fractions: dict, rng) -> dict:
    patients = rng.permutation(np.sort(patients))
    names = list(fractions)
    cuts = np.round(np.cumsum([fractions[n] for n in names]) / sum(fractions.values())
                    * len(patients)).astype(int)
    group, start = {}, 0
    for name, end in zip(names, cuts):
        group.update({p: name for p in patients[start:end]})
        start = end
    return group


def make_split(stays: pd.DataFrame, fractions: dict, seed: int = 0,
               stratify: Optional[str] = None) -> pd.DataFrame:
    """Returns stay_id, subject_id, split. Deterministic given seed and the set of patients.

    stratify=None:        random split of patients.
    stratify="any_event": patients with at least one outcome event (any `*_event_hour`)
                          and patients without are split separately, so every group gets
                          a similar share of patients with events.
    """
    rng = np.random.default_rng(seed)
    if stratify is None or stratify is False:
        group = _assign(stays["subject_id"].unique(), fractions, rng)
    elif stratify == "any_event":
        ev_cols = [c for c in stays.columns if c.endswith("_event_hour")]
        if not ev_cols:
            raise ValueError("stratify='any_event' needs *_event_hour columns in stays")
        has_event = stays[ev_cols].notna().any(axis=1).groupby(stays["subject_id"]).any()
        group = {}
        for value in (True, False):
            group.update(_assign(has_event.index[has_event == value].to_numpy(), fractions, rng))
    else:
        raise ValueError(f"unknown stratify option {stratify!r} (use null or 'any_event')")
    out = stays[["stay_id", "subject_id"]].copy()
    out["split"] = out["subject_id"].map(group)
    return out
