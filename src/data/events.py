"""Event time of each outcome, in hours since ICU admission (NaN = no event).

The function used is set by `outcomes.<name>.event` in configs/data.yaml.
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict

import pandas as pd

from .io import read_filtered

EVENTS: Dict[str, Callable[..., pd.Series]] = {}


def event(name: str):
    def deco(fn):
        EVENTS[name] = fn
        return fn
    return deco


def _hours(t: pd.Series, stays: pd.DataFrame) -> pd.Series:
    """Timestamps per stay_id to hours since intime."""
    t = stays["stay_id"].map(t)
    return ((t - stays["intime"]) / pd.Timedelta(hours=1)).astype(float)


@event("first_input")
def first_input(mimic_dir: Path, stays: pd.DataFrame, itemids, **_) -> pd.Series:
    """First start of one of `itemids` in inputevents (amount > 0, not rewritten)."""
    ie = read_filtered(Path(mimic_dir) / "icu/inputevents.csv.gz",
                       ["stay_id", "starttime", "itemid", "amount", "statusdescription"],
                       set(itemids), ["starttime"], ids=("stay_id", stays["stay_id"]))
    ie = ie[(ie["amount"] > 0) & (ie["statusdescription"] != "Rewritten")]
    return _hours(ie.groupby("stay_id")["starttime"].min(), stays)


@event("death")
def death(mimic_dir: Path, stays: pd.DataFrame, max_hours_after_discharge=None, **_) -> pd.Series:
    """In-hospital death. Deaths later than `max_hours_after_discharge` after ICU discharge
    count as survival."""
    hours = ((stays["deathtime"] - stays["intime"]) / pd.Timedelta(hours=1)).astype(float)
    if max_hours_after_discharge is not None:
        late = stays["deathtime"] > stays["outtime"] + pd.Timedelta(hours=max_hours_after_discharge)
        hours[late.to_numpy()] = float("nan")
    return hours


def compute_event_hours(mimic_dir: Path, stays: pd.DataFrame, outcomes: dict) -> pd.DataFrame:
    """One column <outcome>_event_hour per outcome."""
    out = pd.DataFrame(index=stays.index)
    for name, spec in outcomes.items():
        params = {k: v for k, v in spec.items() if k not in ("event", "horizons")}
        out[f"{name}_event_hour"] = EVENTS[spec["event"]](mimic_dir, stays, **params).to_numpy()
    return out
