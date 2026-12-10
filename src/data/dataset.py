"""A processed dataset (the folder written by src.data.build_dataset) and its rows.

    ds = Dataset("data/processed/demo")
    rows = ds.rows("vaso_4h", "train")   # at-risk prediction times: stay_id, pred_hour, y, w
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.config import DataConfig


class Dataset:
    """Tables written by build_dataset."""

    def __init__(self, path: Path):
        path = Path(path)
        self.cfg = DataConfig(yaml.safe_load((path / "data_config.yaml").read_text()))
        self.cfg.check()
        self.hourly = pd.read_parquet(path / "hourly.parquet")
        self.labels = pd.read_parquet(path / "labels.parquet")
        self.static = pd.read_parquet(path / "static.parquet")
        self.split = pd.read_parquet(path / "split.parquet")
        if (self.split.groupby("subject_id")["split"].nunique() > 1).any():
            raise ValueError("a patient is in more than one split")
        self.variables = [v for v in self.cfg.dynamic_variables if v in self.hourly]

    def rows(self, task: str, part: str, weighting: str = "none") -> pd.DataFrame:
        """At-risk prediction times of one split, with label y and weight w."""
        sp = self.split[self.split["split"] == part]
        d = self.labels[["stay_id", "pred_hour", task]].dropna().merge(
            sp[["stay_id", "subject_id"]], on="stay_id", how="inner")
        d = d.rename(columns={task: "y"}).reset_index(drop=True)
        d["w"] = row_weights(d["stay_id"], weighting)
        return d


def row_weights(stay_id: pd.Series, weighting: str) -> np.ndarray:
    if weighting in (None, "none"):
        return np.ones(len(stay_id))
    if weighting != "stay":
        raise ValueError(f"weighting must be 'stay' or 'none', not {weighting!r}")
    w = 1.0 / stay_id.map(stay_id.value_counts()).to_numpy(dtype=float)
    return w / w.mean() if len(w) else w


def cap_rows(d: pd.DataFrame, n, seed: int) -> pd.DataFrame:
    """Random subset of at most n rows."""
    if n is None or len(d) <= n:
        return d
    keep = np.sort(np.random.default_rng(seed).choice(len(d), int(n), replace=False))
    return d.iloc[keep].reset_index(drop=True)
