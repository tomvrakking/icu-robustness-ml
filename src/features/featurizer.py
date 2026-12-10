"""Feature matrix of a dataset: summary features per prediction time plus static inputs.

The featurizer is fitted on the training split (static categories) and saved with each
model, so robustness can rebuild the features from a corrupted hourly table the same way.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.dataset import Dataset
from src.features.hold import hold_values, lab_hold
from src.features.summary import StaticEncoder, build_features, feature_names


class Featurizer:
    """Builds the feature matrix (hourly can be a corrupted table)."""

    def __init__(self, ds: Dataset, settings: dict, chunk_stays: int):
        self.settings, self.chunk_stays, self.variables = settings, chunk_stays, ds.variables
        self.labs = [v for v in ds.cfg.labs if v in ds.variables]
        train = ds.split.loc[ds.split["split"] == "train", "stay_id"]
        self.encoder = StaticEncoder().fit(ds.static[ds.static["stay_id"].isin(train)])
        self.names = feature_names(self.variables, settings) + self.encoder.names

    def __call__(self, hourly: pd.DataFrame, static: pd.DataFrame, rows: pd.DataFrame) -> np.ndarray:
        st = self.encoder.transform(static, rows["stay_id"].to_numpy())
        hold = self.settings.get("lab_hold_hours")
        return build_features(hourly, rows, self.variables, self.settings, st, self.chunk_stays,
                              hold_hours={v: hold for v in self.labs} if hold else None)

    def grid(self, hourly: pd.DataFrame) -> pd.DataFrame:
        """Hourly grid with labs visible for grid_lab_hold_hours (input of sequence models;
        null = off, the grid is returned unchanged)."""
        return hold_values(hourly, lab_hold(self.variables, self.labs,
                                            self.settings.get("grid_lab_hold_hours")))


def make_featurizer(ds: Dataset, mcfg: dict):
    """features.kind: summary (default), chronos or both (src.features.chronos)."""
    kind = mcfg["features"].get("kind", "summary")
    if kind == "summary":
        return Featurizer(ds, mcfg["features"], mcfg["training"]["chunk_stays"])
    from src.features.chronos import ChronosFeaturizer  # needs torch, imported only here
    return ChronosFeaturizer(ds, mcfg, kind)
