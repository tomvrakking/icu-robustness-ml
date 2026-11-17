"""Extract the cohort and the hourly table from MIMIC-IV.

Conventions (no future data):
  * ``hour`` = floor((availability_time - intime) / 1h). Bin ``h`` holds what
    became available in [intime + h, intime + h + 1).
  * A prediction at hour ``T`` may only use bins ``h < T`` (see labels.py).
  * Labs use the time the result was stored, not when blood was drawn.

All study-design choices come from configs/data.yaml (a ``DataConfig``).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DataConfig

from .events import compute_event_hours
from .io import read_filtered


def hour_bin(times: pd.Series, intime: pd.Series) -> np.ndarray:
    """Hour bin of each timestamp relative to ICU admission (floor)."""
    return np.floor((times - intime) / pd.Timedelta(hours=1)).to_numpy()


# ---------------------------------------------------------------------------
# Cohort / stays
# ---------------------------------------------------------------------------
def load_stays(mimic_dir: Path, cfg: DataConfig) -> pd.DataFrame:
    """One row per ICU stay: times, demographics and event hour of each outcome."""
    mimic_dir = Path(mimic_dir)
    stays = pd.read_csv(mimic_dir / "icu/icustays.csv.gz", parse_dates=["intime", "outtime"])
    pats = pd.read_csv(mimic_dir / "hosp/patients.csv.gz",
                       usecols=["subject_id", "gender", "anchor_age", "anchor_year"])
    adm = pd.read_csv(mimic_dir / "hosp/admissions.csv.gz",
                      usecols=["hadm_id", "deathtime"], parse_dates=["deathtime"])
    stays = stays.merge(pats, on="subject_id", how="left").merge(adm, on="hadm_id", how="left")

    stays["age"] = stays["anchor_age"] + (stays["intime"].dt.year - stays["anchor_year"])
    stays["sex_male"] = (stays["gender"] == "M").astype(np.float32)
    stays["los_hours"] = (stays["outtime"] - stays["intime"]) / pd.Timedelta(hours=1)
    stays["first_stay"] = stays.groupby("subject_id")["intime"].rank(method="first") == 1
    stays = stays.reset_index(drop=True)
    stays = pd.concat([stays, compute_event_hours(mimic_dir, stays, cfg.outcomes)], axis=1)

    cols = ["subject_id", "hadm_id", "stay_id", "first_careunit", "intime", "outtime",
            "los_hours", "first_stay", *cfg.static_variables,
            *[f"{o}_event_hour" for o in cfg.outcomes]]
    return stays[cols].sort_values("stay_id").reset_index(drop=True)


def apply_cohort(stays: pd.DataFrame, cfg: DataConfig) -> tuple:
    """Apply cohort rules from the config. Returns (kept stays, counts per step)."""
    c, first_T = cfg.cohort, cfg.timing["first_prediction_hour"]
    steps = [
        ("age", stays["age"] >= c["min_age"]),
        ("ICU stay longer than first prediction hour", stays["los_hours"] > first_T),
    ]
    if c.get("first_stay_only"):
        steps.append(("first ICU stay only", stays["first_stay"]))
    if c.get("exclude_first_careunits"):
        steps.append(("excluded care units", ~stays["first_careunit"].isin(c["exclude_first_careunits"])))
    if c.get("exclude_vaso_before_hour") is not None and "vaso_event_hour" in stays:
        steps.append(("on vasopressors at admission",
                      ~(stays["vaso_event_hour"] < c["exclude_vaso_before_hour"])))
    keep = pd.Series(True, index=stays.index)
    counts = [("all stays", len(stays))]
    for name, cond in steps:
        keep &= cond
        counts.append((name, int(keep.sum())))
    return stays[keep].reset_index(drop=True), counts


# ---------------------------------------------------------------------------
# Hourly table
# ---------------------------------------------------------------------------
def _map_items(spec: dict):
    item2var = {i: name for name, s in spec.items() for i in s["itemids"]}
    lo = {k: s["range"][0] for k, s in spec.items()}
    hi = {k: s["range"][1] for k, s in spec.items()}
    return item2var, lo, hi


def _plausible(df: pd.DataFrame, lo: dict, hi: dict) -> pd.DataFrame:
    return df[(df["valuenum"] >= df["variable"].map(lo)) & (df["valuenum"] <= df["variable"].map(hi))]


def load_chart_events(mimic_dir: Path, stays: pd.DataFrame, cfg: DataConfig) -> pd.DataFrame:
    tcol = cfg.timing["chart_time_column"]
    item2var, lo, hi = _map_items(cfg.chart_variables)
    ce = read_filtered(Path(mimic_dir) / "icu/chartevents.csv.gz",
                       ["stay_id", tcol, "itemid", "valuenum"], set(item2var), [tcol])
    ce = ce.dropna(subset=["valuenum"])
    f = ce["itemid"].isin(cfg.raw.get("fahrenheit_itemids", []))
    ce.loc[f, "valuenum"] = (ce.loc[f, "valuenum"] - 32) * 5 / 9
    ce["variable"] = ce["itemid"].map(item2var)
    ce = _plausible(ce, lo, hi)

    ce = ce.merge(stays[["stay_id", "intime", "outtime"]], on="stay_id", how="inner")
    ce = ce[(ce[tcol] >= ce["intime"]) & (ce[tcol] < ce["outtime"])]
    ce["hour"] = hour_bin(ce[tcol], ce["intime"])
    return ce[["stay_id", "hour", "variable", "valuenum"]]


def load_lab_events(mimic_dir: Path, stays: pd.DataFrame, cfg: DataConfig) -> pd.DataFrame:
    tcol, pre = cfg.timing["lab_time_column"], cfg.timing["pre_icu_hours"]
    item2var, lo, hi = _map_items(cfg.lab_variables)
    le = read_filtered(Path(mimic_dir) / "hosp/labevents.csv.gz",
                       ["subject_id", "itemid", "charttime", "storetime", "valuenum"],
                       set(item2var), ["charttime", "storetime"])
    le = le.dropna(subset=["valuenum"])
    le["avail"] = le[tcol].fillna(le["charttime"])  # storetime missing -> fall back
    le["variable"] = le["itemid"].map(item2var)
    le = _plausible(le, lo, hi)

    # Labs belong to the patient: attach to the stay whose window
    # [intime - pre_icu_hours, outtime) contains the availability time.
    le = le.merge(stays[["subject_id", "stay_id", "intime", "outtime"]], on="subject_id")
    le = le[(le["avail"] >= le["intime"] - pd.Timedelta(hours=pre)) & (le["avail"] < le["outtime"])]
    le["hour"] = hour_bin(le["avail"], le["intime"])
    return le[["stay_id", "hour", "variable", "valuenum"]]


def load_treatments(mimic_dir: Path, stays: pd.DataFrame, cfg: DataConfig) -> pd.DataFrame:
    """Hourly treatment columns (only if `treatment_variables` is set in the config).

    kind=active: 1 in every ICU hour that overlaps [starttime, endtime).
    kind=amount: sum of `amount` of rows that START in that hour.
    Returns long rows (stay_id, hour, variable, valuenum); absent = 0 (filled later).
    """
    parts = []
    los = stays.set_index("stay_id")["los_hours"]
    for name, spec in cfg.treatment_variables.items():
        cols = ["stay_id", "starttime", "endtime", "itemid", "statusdescription"]
        if spec["kind"] == "amount":
            cols.append("amount")
        tr = read_filtered(Path(mimic_dir) / f"icu/{spec['table']}.csv.gz", cols,
                           set(spec["itemids"]), ["starttime", "endtime"])
        tr = tr[tr["statusdescription"] != "Rewritten"]
        tr = tr.merge(stays[["stay_id", "intime"]], on="stay_id", how="inner")
        start = hour_bin(tr["starttime"], tr["intime"])
        if spec["kind"] == "amount":
            df = pd.DataFrame({"stay_id": tr["stay_id"].to_numpy(), "hour": start,
                               "valuenum": tr["amount"].to_numpy()})
            df = df[df["hour"] >= 0].groupby(["stay_id", "hour"], as_index=False)["valuenum"].sum()
        elif spec["kind"] == "active":
            end = np.ceil((tr["endtime"] - tr["intime"]) / pd.Timedelta(hours=1)).to_numpy()
            last = np.ceil(tr["stay_id"].map(los).to_numpy()) - 1
            rows = [(sid, hr) for sid, s, e, l in zip(tr["stay_id"], start, end, last)
                    for hr in range(int(max(s, 0)), int(min(e - 1, l)) + 1)]
            df = pd.DataFrame(rows, columns=["stay_id", "hour"]).drop_duplicates()
            df["valuenum"] = 1.0
        else:
            raise ValueError(f"unknown treatment kind {spec['kind']!r}")
        parts.append(df.assign(variable=name))
    return pd.concat(parts, ignore_index=True) if parts else \
        pd.DataFrame(columns=["stay_id", "hour", "valuenum", "variable"])


def build_hourly(mimic_dir: Path, stays: pd.DataFrame, cfg: DataConfig) -> pd.DataFrame:
    """Dense grid (stay_id, hour) x dynamic variables; NaN = not measured.

    Hours run from -pre_icu_hours (only labs there) to the last ICU hour.
    Several values in one hour are averaged. No gap filling here: that is done
    model-side, after corruption.
    """
    parts = [load_chart_events(mimic_dir, stays, cfg), load_lab_events(mimic_dir, stays, cfg)]
    if cfg.treatments:
        parts.append(load_treatments(mimic_dir, stays, cfg))
    events = pd.concat([p for p in parts if len(p)], ignore_index=True)
    events["hour"] = events["hour"].astype(np.int32)
    wide = events.groupby(["stay_id", "hour", "variable"])["valuenum"].mean().unstack("variable")

    for name, d in cfg.derived.items():  # e.g. GCS = sum of components, only if all present
        comps = d["sum_of"]
        have = [c for c in comps if c in wide]
        wide[name] = wide[have].sum(axis=1, min_count=len(comps)) if len(have) == len(comps) else np.nan
        wide = wide.drop(columns=have)

    pre = cfg.timing["pre_icu_hours"]
    last = np.ceil(stays["los_hours"].to_numpy(dtype=float)).astype(np.int64)
    grid = pd.DataFrame({
        "stay_id": np.repeat(stays["stay_id"].to_numpy(), last + pre),
        "hour": np.concatenate([np.arange(-pre, n) for n in last]) if len(last) else [],
    })
    hourly = grid.merge(wide.reset_index(), on=["stay_id", "hour"], how="left")
    cols = cfg.dynamic_variables
    for c in cols:
        if c not in hourly:
            hourly[c] = np.nan
    hourly = hourly[["stay_id", "hour", *cols]]
    # Treatments: no record during the ICU stay means "not given" (0); unknown before admission.
    icu = hourly["hour"] >= 0
    for c in cfg.treatments:
        hourly.loc[icu, c] = hourly.loc[icu, c].fillna(0.0)
    hourly[cols] = hourly[cols].astype(np.float32)
    hourly["hour"] = hourly["hour"].astype(np.int32)
    return hourly.sort_values(["stay_id", "hour"]).reset_index(drop=True)
