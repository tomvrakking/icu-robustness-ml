"""Patient-level train / val / test split (all stays of a patient in the same group)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def make_split(stays: pd.DataFrame, fractions: dict, seed: int = 0) -> pd.DataFrame:
    """Returns stay_id, subject_id, split. Deterministic given seed and the set of patients."""
    patients = np.sort(stays["subject_id"].unique())
    rng = np.random.default_rng(seed)
    patients = rng.permutation(patients)
    names = list(fractions)
    cuts = np.round(np.cumsum([fractions[n] for n in names]) / sum(fractions.values())
                    * len(patients)).astype(int)
    group = {}
    start = 0
    for name, end in zip(names, cuts):
        group.update({p: name for p in patients[start:end]})
        start = end
    out = stays[["stay_id", "subject_id"]].copy()
    out["split"] = out["subject_id"].map(group)
    return out
