"""Cohort and hourly table from MIMIC-IV.

Bin h holds what became available in [intime + h, intime + h + 1). With time_basis
"entered" a record counts from when it was stored, with "happened" from its charttime.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DataConfig

from .events import compute_event_hours
from .io import read_filtered

# for these kinds, no record in the ICU means 0
FILL_ZERO_KINDS = {"active", "amount", "balance", "charted_flag"}
LONG = ["stay_id", "hour", "variable", "valuenum"]


def hour_bin(times: pd.Series, intime: pd.Series) -> np.ndarray:
    """Hour bin relative to ICU admission."""
    return np.floor((times - intime) / pd.Timedelta(hours=1)).to_numpy()


def history_hours(stays: pd.DataFrame, cfg: DataConfig) -> np.ndarray:
    """Hours of history kept before ICU admission."""
    start = cfg.timing["history_start"]
    if start == "hospital_arrival":
        arrival = stays[["admittime", "edregtime"]].min(axis=1)
        hours = np.ceil((stays["intime"] - arrival) / pd.Timedelta(hours=1)).fillna(0)
        return np.clip(hours.to_numpy(), 0, None).astype(np.int64)
    return np.full(len(stays), int(start), dtype=np.int64)


def available_time(df: pd.DataFrame, cfg: DataConfig, happened: str = "charttime",
                   entered: str = "storetime") -> pd.Series:
    """Time from which a record counts (see timing.time_basis)."""
    basis = cfg.timing.get("time_basis", "entered")
    if basis == "happened":
        return df[happened]
    if basis != "entered":
        raise ValueError(f"time_basis must be 'entered' or 'happened', not {basis!r}")
    return np.maximum(df[happened], df[entered].fillna(df[happened]))


def _empty() -> pd.DataFrame:
    return pd.DataFrame(columns=LONG)


def _in_range(values: pd.Series, spec: dict) -> pd.Series:
    if "range" not in spec:
        return pd.Series(True, index=values.index)
    lo, hi = spec["range"]
    return (values >= lo) & (values <= hi)


def load_base_stays(mimic_dir: Path, cfg: DataConfig, sample_patients: int = None,
                    seed: int = 0) -> pd.DataFrame:
    """One row per ICU stay. sample_patients keeps a random subset of patients."""
    mimic_dir = Path(mimic_dir)
    stays = pd.read_csv(mimic_dir / "icu/icustays.csv.gz", parse_dates=["intime", "outtime"])
    if sample_patients is not None:
        pats = np.sort(stays["subject_id"].unique())
        if sample_patients < len(pats):
            pats = np.random.default_rng(seed).choice(pats, sample_patients, replace=False)
        stays = stays[stays["subject_id"].isin(pats)].reset_index(drop=True)
    pats = pd.read_csv(mimic_dir / "hosp/patients.csv.gz",
                       usecols=["subject_id", "gender", "anchor_age", "anchor_year"])
    adm = pd.read_csv(mimic_dir / "hosp/admissions.csv.gz",
                      usecols=["hadm_id", "admittime", "edregtime", "deathtime",
                               "admission_type", "admission_location"],
                      parse_dates=["admittime", "edregtime", "deathtime"])
    stays = stays.merge(pats, on="subject_id", how="left").merge(adm, on="hadm_id", how="left")

    stays["age"] = stays["anchor_age"] + (stays["intime"].dt.year - stays["anchor_year"])
    stays["sex_male"] = (stays["gender"] == "M").astype(np.float32)
    stays["los_hours"] = (stays["outtime"] - stays["intime"]) / pd.Timedelta(hours=1)
    stays["first_stay"] = stays.groupby("subject_id")["intime"].rank(method="first") == 1
    stays["pre_icu_hours"] = history_hours(stays, cfg)
    return stays.sort_values("stay_id").reset_index(drop=True)


def add_events(event_dir: Path, stays: pd.DataFrame, cfg: DataConfig) -> pd.DataFrame:
    """Adds static chart inputs and outcome event hours."""
    stays = stays.reset_index(drop=True)
    stays = stays.merge(load_static_chart(event_dir, stays, cfg), on="stay_id", how="left")
    stays = pd.concat([stays, compute_event_hours(event_dir, stays, cfg.outcomes)], axis=1)
    cols = ["subject_id", "hadm_id", "stay_id", "intime", "outtime", "los_hours",
            "pre_icu_hours", "first_stay",
            *[c for c in cfg.static_variables if c not in ("first_careunit",)], "first_careunit",
            *[f"{o}_event_hour" for o in cfg.outcomes]]
    return stays[cols].sort_values("stay_id").reset_index(drop=True)


def load_stays(mimic_dir: Path, cfg: DataConfig, sample_patients: int = None,
               seed: int = 0) -> pd.DataFrame:
    """Stays with static inputs and event hours."""
    return add_events(mimic_dir, load_base_stays(mimic_dir, cfg, sample_patients, seed), cfg)


def load_static_chart(mimic_dir: Path, stays: pd.DataFrame, cfg: DataConfig) -> pd.DataFrame:
    """First valid value per stay (height, admission weight)."""
    specs = cfg.raw.get("static_chart_items") or {}
    out = pd.DataFrame({"stay_id": stays["stay_id"]})
    if not specs:
        return out
    item2var = {i: n for n, s in specs.items() for i in s["itemids"]}
    ce = read_filtered(Path(mimic_dir) / "icu/chartevents.csv.gz",
                       ["stay_id", "charttime", "storetime", "itemid", "valuenum"], set(item2var),
                       ["charttime", "storetime"], ids=("stay_id", stays["stay_id"]))
    ce["variable"] = ce["itemid"].map(item2var)
    ce["avail"] = available_time(ce, cfg)
    if cfg.timing.get("time_basis", "entered") == "entered":
        # must be known at the first prediction
        first = stays.set_index("stay_id")["intime"] + pd.Timedelta(
            hours=cfg.timing["first_prediction_hour"])
        ce = ce[ce["avail"] < ce["stay_id"].map(first)]
    for name, spec in specs.items():
        x = ce[(ce["variable"] == name) & ce["valuenum"].notna()]
        x = x[_in_range(x["valuenum"], spec)].sort_values("avail", kind="stable")
        out = out.merge(x.groupby("stay_id")["valuenum"].first().rename(name), on="stay_id",
                        how="left")
    return out


def apply_cohort(stays: pd.DataFrame, cfg: DataConfig) -> tuple:
    """Returns the kept stays and the number left after each rule."""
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


# Loaders below return long rows (stay_id, hour, variable, valuenum), one per hour.
def _icu_window(df: pd.DataFrame, tcol: str, stays: pd.DataFrame) -> pd.DataFrame:
    df = df.merge(stays[["stay_id", "intime", "outtime"]], on="stay_id", how="inner")
    df = df[(df[tcol] >= df["intime"]) & (df[tcol] < df["outtime"])].copy()
    df["hour"] = hour_bin(df[tcol], df["intime"])
    return df


def load_chart(mimic_dir: Path, stays: pd.DataFrame, specs: dict, cfg: DataConfig) -> pd.DataFrame:
    """Chart inputs (mean, components, text_map, charted_flag)."""
    if not specs:
        return _empty()
    tcol = "avail"
    items = set()
    for s in specs.values():
        items |= set(s.get("itemids", []))
        for comp in (s.get("components") or {}).values():
            items |= set(comp)
    text_items = {i for s in specs.values() if s.get("kind") in ("text_map", "charted_flag")
                  for i in s.get("itemids", [])} | {i for s in specs.values()
                                                    if s.get("unscorable_verbal")
                                                    for i in s["components"]["verbal"]}
    ce = read_filtered(Path(mimic_dir) / "icu/chartevents.csv.gz",
                       ["stay_id", "charttime", "storetime", "itemid", "value", "valuenum"], items,
                       ["charttime", "storetime"], ids=("stay_id", stays["stay_id"]),
                       # drop text we don't need to save memory
                       transform=lambda c: c.assign(value=c["value"].where(c["itemid"].isin(text_items))))
    ce["avail"] = available_time(ce, cfg)
    ce = _icu_window(ce, tcol, stays)
    los_last = stays.set_index("stay_id")["los_hours"].pipe(np.ceil).astype(int) - 1

    parts = []
    for name, spec in specs.items():
        kind = spec.get("kind", "mean")
        if kind == "components":
            # GCS = sum of components. If intubated, verbal can't be scored:
            # use eye + motor and set the flag.
            unscorable = set(spec.get("unscorable_verbal", []))
            per, flag = [], None
            for comp, ids in spec["components"].items():
                x = ce[ce["itemid"].isin(ids) & ce["valuenum"].notna()]
                if comp == "verbal" and unscorable:
                    bad = x["value"].isin(unscorable)
                    flag = bad.groupby([x["stay_id"], x["hour"]]).max().astype(float)
                    x = x[~bad]
                per.append(x.groupby(["stay_id", "hour"])["valuenum"].mean().rename(comp))
            wide = pd.concat(per, axis=1)
            v = wide.sum(axis=1, min_count=len(per))
            if flag is not None:
                tube = flag.reindex(wide.index).fillna(0).astype(bool)
                others = wide.drop(columns="verbal")
                v[tube] = others[tube].sum(axis=1, min_count=others.shape[1])
                parts.append(flag.rename("valuenum").reset_index()
                             .assign(variable=spec["flag_variable"]))
            v = v.dropna()
            v = v[_in_range(v, spec)]
            parts.append(v.rename("valuenum").reset_index().assign(variable=name))
        elif kind == "derived_flag":
            continue  # made by its parent (gcs)
        elif kind == "text_map":
            x = ce[ce["itemid"].isin(spec["itemids"])].copy()
            x["valuenum"] = x["value"].map(spec["mapping"])
            x = x.dropna(subset=["valuenum"]).sort_values(tcol, kind="stable")
            v = x.groupby(["stay_id", "hour"])["valuenum"].last()
            parts.append(v.reset_index().assign(variable=name))
        elif kind == "charted_flag":
            has_entry = ce["value"].notna() | ce["valuenum"].notna()
            x = ce[ce["itemid"].isin(spec["itemids"]) & has_entry
                   & ~ce["value"].isin(spec.get("exclude_values", []))]
            hold = int(spec.get("hold_hours", 1))
            rows = set()
            for sid, hrs in x.groupby("stay_id")["hour"]:
                last = los_last.get(sid, -1)
                for k in hrs.unique():  # 1 for `hold` hours after each entry
                    rows.update((sid, hr) for hr in range(int(k), min(int(k) + hold, last + 1)))
            df = pd.DataFrame(sorted(rows), columns=["stay_id", "hour"])
            parts.append(df.assign(valuenum=1.0, variable=name))
        elif kind == "mean":
            x = ce[ce["itemid"].isin(spec["itemids"]) & ce["valuenum"].notna()].copy()
            f = x["itemid"].isin(spec.get("fahrenheit_itemids", []))
            x.loc[f, "valuenum"] = (x.loc[f, "valuenum"] - 32) * 5 / 9
            if spec.get("fraction_to_percent"):
                x.loc[x["valuenum"] <= 1, "valuenum"] *= 100
            x = x[_in_range(x["valuenum"], spec)]
            v = x.groupby(["stay_id", "hour"])["valuenum"].mean()
            parts.append(v.reset_index().assign(variable=name))
        else:
            raise ValueError(f"{name}: kind {kind!r} not supported for source chart")
    return pd.concat([p for p in parts if len(p)] or [_empty()], ignore_index=True)


def load_labs(mimic_dir: Path, stays: pd.DataFrame, specs: dict, cfg: DataConfig) -> pd.DataFrame:
    """Lab inputs, also before ICU admission."""
    if not specs:
        return _empty()
    item2var = {i: n for n, s in specs.items() for i in s["itemids"]}
    le = read_filtered(Path(mimic_dir) / "hosp/labevents.csv.gz",
                       ["subject_id", "itemid", "charttime", "storetime", "valuenum"],
                       set(item2var), ["charttime", "storetime"], ids=("subject_id", stays["subject_id"]))
    le = le.dropna(subset=["valuenum"])
    le["avail"] = available_time(le, cfg)
    le["variable"] = le["itemid"].map(item2var)
    lo = le["variable"].map({n: s["range"][0] for n, s in specs.items()})
    hi = le["variable"].map({n: s["range"][1] for n, s in specs.items()})
    le = le[(le["valuenum"] >= lo) & (le["valuenum"] <= hi)]
    # labs are per patient: assign them to the stay they fall in
    le = le.merge(stays[["subject_id", "stay_id", "intime", "outtime", "pre_icu_hours"]],
                  on="subject_id")
    start = le["intime"] - pd.to_timedelta(le["pre_icu_hours"], unit="h")
    le = le[(le["avail"] >= start) & (le["avail"] < le["outtime"])].copy()
    le["hour"] = hour_bin(le["avail"], le["intime"])
    return le.groupby(["stay_id", "hour", "variable"], as_index=False)["valuenum"].mean()


def _read_outputs(mimic_dir: Path, stays: pd.DataFrame, cfg: DataConfig, itemids=None):
    oe = read_filtered(Path(mimic_dir) / "icu/outputevents.csv.gz",
                       ["stay_id", "charttime", "storetime", "itemid", "value"], itemids,
                       ["charttime", "storetime"], ids=("stay_id", stays["stay_id"]))
    oe["avail"] = available_time(oe, cfg)
    return _icu_window(oe.dropna(subset=["value"]), "avail", stays)


def load_outputs(mimic_dir: Path, stays: pd.DataFrame, specs: dict, cfg: DataConfig) -> pd.DataFrame:
    """Output inputs, summed per hour (`subtract` items count negative)."""
    if not specs:
        return _empty()
    items = {i for s in specs.values() for i in s["itemids"] + s.get("subtract", [])}
    oe = _read_outputs(mimic_dir, stays, cfg, items)
    parts = []
    for name, spec in specs.items():
        x = oe[oe["itemid"].isin(spec["itemids"] + spec.get("subtract", []))].copy()
        x = x[_in_range(x["value"], spec)]
        x.loc[x["itemid"].isin(spec.get("subtract", [])), "value"] *= -1
        v = x.groupby(["stay_id", "hour"])["value"].sum().rename("valuenum")
        parts.append(v.reset_index().assign(variable=name))
    return pd.concat([p for p in parts if len(p)] or [_empty()], ignore_index=True)


def _outcome_items(cfg: DataConfig) -> set:
    return {i for o in cfg.outcomes.values() for i in o.get("itemids", [])}


def _read_intervals(mimic_dir: Path, table: str, stays: pd.DataFrame, cols: list,
                    itemids=None, where=None) -> pd.DataFrame:
    tr = read_filtered(Path(mimic_dir) / f"icu/{table}.csv.gz",
                       ["stay_id", "starttime", "endtime", "storetime", "itemid",
                        "statusdescription", *cols], itemids, ["starttime", "endtime", "storetime"],
                       where=where, ids=("stay_id", stays["stay_id"]))
    tr = tr[tr["statusdescription"] != "Rewritten"]
    return tr.merge(stays[["stay_id", "intime"]], on="stay_id", how="inner")


def _known_time(tr: pd.DataFrame, spec: dict, cfg: DataConfig) -> pd.Series:
    """Time from which a treatment counts (known_from overrides time_basis)."""
    basis = {"start": "happened", "charted": "entered"}.get(spec.get("known_from"),
                                                          cfg.timing.get("time_basis", "entered"))
    if basis == "happened":
        return tr["starttime"]
    return np.maximum(tr["starttime"], tr["storetime"].fillna(tr["starttime"]))


def _amount_rows(tr: pd.DataFrame, cfg: DataConfig) -> pd.DataFrame:
    """Volume counted in the hour the infusion ended."""
    end = tr["endtime"].fillna(tr["starttime"])
    if cfg.timing.get("time_basis", "entered") == "entered":
        end = np.maximum(end, tr["storetime"].fillna(end))
    df = pd.DataFrame({"stay_id": tr["stay_id"].to_numpy(), "hour": hour_bin(end, tr["intime"]),
                       "valuenum": tr["amount"].to_numpy()})
    return df[df["hour"] >= 0].groupby(["stay_id", "hour"], as_index=False)["valuenum"].sum()


def load_intervals(mimic_dir: Path, stays: pd.DataFrame, specs: dict, cfg: DataConfig) -> pd.DataFrame:
    """Input and procedure inputs (active, amount, balance)."""
    if not specs:
        return _empty()
    cfg.check()
    banned = _outcome_items(cfg)  # no vasopressors, even as volume
    table = {"input": "inputevents", "procedure": "procedureevents"}
    los_last = stays.set_index("stay_id")["los_hours"].pipe(np.ceil).astype(int) - 1
    all_ml = None
    parts = []
    for name, spec in specs.items():
        kind = spec["kind"]
        if kind in ("amount", "balance") and (spec.get("all_ml_items") or kind == "balance"):
            if all_ml is None:
                all_ml = _read_intervals(
                    mimic_dir, "inputevents", stays, ["amount", "amountuom"],
                    where=lambda c: (c["amountuom"].astype(str).str.lower() == "ml") & ~c["itemid"].isin(banned))
            tr = all_ml
        else:
            cols = ["amount"] if kind == "amount" else []
            tr = _read_intervals(mimic_dir, table[spec["source"]], stays, cols, set(spec["itemids"]))
        if kind == "amount":
            df = _amount_rows(tr, cfg)
        elif kind == "balance":
            fin = _amount_rows(tr, cfg).set_index(["stay_id", "hour"])["valuenum"]
            out = _read_outputs(mimic_dir, stays, cfg).groupby(["stay_id", "hour"])["value"].sum()
            df = fin.sub(out, fill_value=0).rename("valuenum").reset_index()
        elif kind == "active":
            known = _known_time(tr, spec, cfg)
            start = hour_bin(known, tr["intime"])
            endtime = tr["endtime"].fillna(known + pd.Timedelta(hours=1))  # no end: 1 h
            end = np.ceil((endtime - tr["intime"]) / pd.Timedelta(hours=1)).to_numpy()
            last = tr["stay_id"].map(los_last).to_numpy()
            rows = {(sid, hr) for sid, s, e, l in zip(tr["stay_id"], start, end, last)
                    for hr in range(int(max(s, 0)), int(min(max(e - 1, s), l)) + 1)}
            df = pd.DataFrame(sorted(rows), columns=["stay_id", "hour"]).assign(valuenum=1.0)
        else:
            raise ValueError(f"{name}: kind {kind!r} not supported for source {spec['source']}")
        parts.append(df.assign(variable=name))
    return pd.concat([p for p in parts if len(p)] or [_empty()], ignore_index=True)


def build_hourly(mimic_dir: Path, stays: pd.DataFrame, cfg: DataConfig) -> pd.DataFrame:
    """One row per (stay_id, hour) from -pre_icu_hours to the end of the stay; NaN = not measured.
    No gap filling, except 0 for the FILL_ZERO_KINDS."""
    specs = cfg.all_variable_specs
    by_source = {}
    for name, spec in specs.items():
        by_source.setdefault(spec["source"], {})[name] = spec
    parts = [
        load_chart(mimic_dir, stays, by_source.get("chart", {}), cfg),
        load_labs(mimic_dir, stays, by_source.get("lab", {}), cfg),
        load_outputs(mimic_dir, stays, by_source.get("output", {}), cfg),
        load_intervals(mimic_dir, stays,
                       {**by_source.get("input", {}), **by_source.get("procedure", {})}, cfg),
    ]
    events = pd.concat([p for p in parts if len(p)], ignore_index=True)
    events["hour"] = events["hour"].astype(np.int32)
    wide = events.pivot_table(index=["stay_id", "hour"], columns="variable", values="valuenum",
                              aggfunc="first")

    pre = stays["pre_icu_hours"].to_numpy(dtype=np.int64)
    last = np.ceil(stays["los_hours"].to_numpy(dtype=float)).astype(np.int64)
    grid = pd.DataFrame({
        "stay_id": np.repeat(stays["stay_id"].to_numpy(), last + pre),
        "hour": np.concatenate([np.arange(-p, n) for p, n in zip(pre, last)]) if len(last) else [],
    })
    hourly = grid.merge(wide.reset_index(), on=["stay_id", "hour"], how="left")
    cols = cfg.dynamic_variables
    for c in cols:
        if c not in hourly:
            hourly[c] = np.nan
    hourly = hourly[["stay_id", "hour", *cols]]
    icu = hourly["hour"] >= 0
    for c in cols:
        if specs[c].get("kind", "mean") in FILL_ZERO_KINDS:
            hourly.loc[icu, c] = hourly.loc[icu, c].fillna(0.0)
    hourly[cols] = hourly[cols].astype(np.float32)
    hourly["hour"] = hourly["hour"].astype(np.int32)
    return hourly.sort_values(["stay_id", "hour"]).reset_index(drop=True)
