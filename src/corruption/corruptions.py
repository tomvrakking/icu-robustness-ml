"""Controlled, reproducible corruptions of the hourly ICU table.

Agreed design:
  * Corruptions act on the raw hourly table (stay_id, hour, variables; NaN = not
    measured), before gap filling / features, so every model sees the same damage.
  * Sizes (noise, spikes, drift) are in units of the TRAINING-set std of each
    variable: ``scales = fit_scales(train_hourly)``.
  * "x % missing" = x % of the *observed* values are removed.
  * ``variables`` may contain group names from configs/data.yaml
    (e.g. "blood_pressure" -> sbp, dbp, map).
  * ``together=[group, ...]``: variables of a group are hit at the same time
    (e.g. an arterial-line artefact affects sbp, dbp and map together).

Every function is deterministic given ``seed`` and returns a ``CorruptionResult``
whose ``mask`` marks exactly which cells were changed.

Kinds of damage (from the supervisor meeting of 2026-11-02):
  missing data        random_missing, block_missing, drop_variables, panel_missing
  sensor artefacts    spikes, gaussian_noise, drift, sensor_detach
  manual entry errors entry_error, unit_error
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Optional, Sequence

import numpy as np
import pandas as pd

from src.config import DataConfig, load_data_config


@dataclass
class CorruptionResult:
    data: pd.DataFrame          # corrupted copy of the hourly table (sorted by stay_id, hour)
    mask: pd.DataFrame          # bool, one column per corrupted variable; True = cell changed
    name: str
    params: dict = field(default_factory=dict)

    def save(self, path: Path) -> None:
        """Save changed-cell coordinates + parameters (no values) for reproducibility."""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        m = self.mask.copy()
        m[["stay_id", "hour"]] = self.data[["stay_id", "hour"]]
        long = m.melt(id_vars=["stay_id", "hour"], var_name="variable", value_name="hit")
        long[long["hit"]].drop(columns="hit").to_parquet(path / "cells.parquet", index=False)
        params = {k: v for k, v in self.params.items() if k != "scales"}
        (path / "params.json").write_text(json.dumps({"name": self.name, **params},
                                                     indent=2, default=str))

    def summary(self) -> pd.Series:
        """Number of changed cells per variable."""
        return self.mask.sum()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _cfg(cfg: Optional[DataConfig]) -> DataConfig:
    return cfg if cfg is not None else load_data_config()


def fit_scales(train_hourly: pd.DataFrame, variables: Optional[Sequence[str]] = None,
               cfg: Optional[DataConfig] = None) -> dict:
    """Per-variable std on the TRAINING split; the unit for all magnitudes."""
    if variables is None:
        variables = [v for v in _cfg(cfg).dynamic_variables if v in train_hourly]
    return {v: float(train_hourly[v].std()) for v in variables}


def _prep(df: pd.DataFrame, variables, default, cfg):
    """Sort + copy; resolve variables (groups allowed); empty mask."""
    cfg = _cfg(cfg)
    if variables is None:
        variables = [v for v in default if v in df.columns]
    else:
        variables = cfg.resolve(variables)
        missing = [v for v in variables if v not in df.columns]
        if missing:
            raise KeyError(f"not in table: {missing}")
    out = df.sort_values(["stay_id", "hour"]).reset_index(drop=True).copy()
    out[variables] = out[variables].astype(np.float64)
    mask = pd.DataFrame(False, index=out.index, columns=variables)
    return out, variables, mask, cfg


def _draw(out, variables, frac, rng, together, cfg) -> Dict[str, np.ndarray]:
    """Which observed cells to hit. Variables in a `together` group share one draw per row."""
    n = len(out)
    shared = {}
    for g in together or []:
        u = rng.random(n)
        for v in cfg.resolve([g]):
            shared.setdefault(v, u)
    hits = {}
    for v in variables:
        u = shared[v] if v in shared else rng.random(n)
        hits[v] = out[v].notna().to_numpy() & (u < frac)
    return hits


def _need_scales(scales, variables) -> dict:
    if scales is None:
        raise ValueError("pass scales=fit_scales(train_hourly); test statistics must not be used")
    return {v: scales[v] for v in variables}


def _random_block(rows: np.ndarray, hours: int, rng) -> np.ndarray:
    start = rng.integers(0, max(len(rows) - hours, 0) + 1)
    return rows[start:start + hours]


def _icu_stays(out):
    """(stay_id, positions of ICU hours) per stay; positions index `out` (0..n-1)."""
    icu = np.flatnonzero(out["hour"].to_numpy() >= 0)
    for sid, pos in out.iloc[icu].groupby("stay_id").indices.items():
        yield sid, icu[pos]


def _result(out, mask, name, **params) -> CorruptionResult:
    return CorruptionResult(out, mask, name, params)


# ---------------------------------------------------------------------------
# Missing data
# ---------------------------------------------------------------------------
def random_missing(df, frac: float, variables=None, together=None, seed: int = 0,
                   cfg=None, **_) -> CorruptionResult:
    """Remove `frac` of the observed values, at random."""
    out, variables, mask, cfg = _prep(df, variables, _cfg(cfg).measured_variables, cfg)
    hits = _draw(out, variables, frac, np.random.default_rng(seed), together, cfg)
    for v in variables:
        out.loc[hits[v], v] = np.nan
        mask[v] = hits[v]
    return _result(out, mask, "random_missing", frac=frac, together=together, seed=seed,
                   variables=variables)


def panel_missing(df, frac: float, panels=("chemistry_panel", "blood_count"), seed: int = 0,
                  cfg=None, **_) -> CorruptionResult:
    """A whole lab panel is missing (e.g. sample lost): all its tests disappear together."""
    res = random_missing(df, frac, variables=list(panels), together=list(panels), seed=seed,
                         cfg=cfg)
    res.name, res.params["panels"] = "panel_missing", list(panels)
    return res


def block_missing(df, hours: int, variables=None, frac_stays: float = 1.0, seed: int = 0,
                  cfg=None, **_) -> CorruptionResult:
    """Disconnected monitor: `hours` consecutive ICU hours of the monitor vitals are lost."""
    c = _cfg(cfg)
    out, variables, mask, cfg = _prep(df, variables, c.resolve(["monitor"]), cfg)
    rng = np.random.default_rng(seed)
    in_block = np.zeros(len(out), dtype=bool)
    for _, rows in _icu_stays(out):
        hit_stay = rng.random() < frac_stays
        block = _random_block(rows, hours, rng)
        if hit_stay:
            in_block[block] = True
    for v in variables:
        hit = in_block & out[v].notna().to_numpy()
        out.loc[hit, v] = np.nan
        mask[v] = hit
    return _result(out, mask, "block_missing", hours=hours, frac_stays=frac_stays, seed=seed,
                   variables=variables)


def drop_variables(df, variables: Sequence[str], seed: int = 0, cfg=None, **_) -> CorruptionResult:
    """Variables never recorded, e.g. ["blood_pressure"] (group) or ["lactate"]."""
    out, variables, mask, cfg = _prep(df, variables, [], cfg)
    for v in variables:
        mask[v] = out[v].notna().to_numpy()
        out[v] = np.nan
    return _result(out, mask, "drop_variables", variables=variables)


def drop_variable(df, variable: str, seed: int = 0, cfg=None, **_) -> CorruptionResult:
    return drop_variables(df, [variable], seed=seed, cfg=cfg)


# ---------------------------------------------------------------------------
# Sensor artefacts (sizes in training-std units)
# ---------------------------------------------------------------------------
def gaussian_noise(df, sigma: float, scales: dict = None, variables=None, seed: int = 0,
                   cfg=None, **_) -> CorruptionResult:
    """Add N(0, (sigma * std_v)^2) to every observed value."""
    out, variables, mask, cfg = _prep(df, variables, _cfg(cfg).measured_variables, cfg)
    scales = _need_scales(scales, variables)
    rng = np.random.default_rng(seed)
    for v in variables:
        obs = out[v].notna().to_numpy()
        noise = rng.normal(0.0, sigma * scales[v], len(out))
        out.loc[obs, v] += noise[obs]
        mask[v] = obs
    return _result(out, mask, "gaussian_noise", sigma=sigma, seed=seed, variables=variables)


def spikes(df, frac: float, magnitude: float = 5.0, scales: dict = None, variables=None,
           together=None, seed: int = 0, cfg=None, **_) -> CorruptionResult:
    """Sudden jumps that make no physiological sense: +/- magnitude * std_v.

    With together=["blood_pressure"], sbp/dbp/map jump at the same hour in the same
    direction (like an arterial-line flush).
    """
    out, variables, mask, cfg = _prep(df, variables, _cfg(cfg).measured_variables, cfg)
    scales = _need_scales(scales, variables)
    rng = np.random.default_rng(seed)
    hits = _draw(out, variables, frac, rng, together, cfg)
    sign = {}
    for g in together or []:
        s = rng.choice([-1.0, 1.0], len(out))
        for v in cfg.resolve([g]):
            sign.setdefault(v, s)
    for v in variables:
        s = sign[v] if v in sign else rng.choice([-1.0, 1.0], len(out))
        out.loc[hits[v], v] += s[hits[v]] * magnitude * scales[v]
        mask[v] = hits[v]
    return _result(out, mask, "spikes", frac=frac, magnitude=magnitude, together=together,
                   seed=seed, variables=variables)


def drift(df, slope: float, scales: dict = None, variables=None, frac_stays: float = 1.0,
          seed: int = 0, cfg=None, **_) -> CorruptionResult:
    """Sensor drift: from a random ICU hour on, add slope * std_v per hour elapsed."""
    c = _cfg(cfg)
    out, variables, mask, cfg = _prep(df, variables, c.resolve(["monitor"]), cfg)
    scales = _need_scales(scales, variables)
    rng = np.random.default_rng(seed)
    elapsed = np.zeros(len(out))
    for _, rows in _icu_stays(out):
        hit_stay = rng.random() < frac_stays
        start = rng.integers(0, len(rows))
        if hit_stay:
            elapsed[rows] = np.clip(np.arange(len(rows)) - start, 0, None)
    for v in variables:
        hit = out[v].notna().to_numpy() & (elapsed > 0)
        out.loc[hit, v] += elapsed[hit] * slope * scales[v]
        mask[v] = hit
    return _result(out, mask, "drift", slope=slope, frac_stays=frac_stays, seed=seed,
                   variables=variables)


def sensor_detach(df, hours: int, variables=("spo2", "heart_rate"), mode: str = "floor",
                  frac_stays: float = 1.0, seed: int = 0, cfg=None, **_) -> CorruptionResult:
    """Badly attached / detached sensor: values are *wrong*, not missing (no alarm flag).

    mode="floor":  readings fall to the bottom of the plausible range (e.g. SpO2 ~ 1 %)
    mode="freeze": the last reading before the block is repeated (frozen signal)
    """
    if mode not in ("floor", "freeze"):
        raise ValueError("mode must be 'floor' or 'freeze'")
    c = _cfg(cfg)
    out, variables, mask, cfg = _prep(df, list(variables), [], cfg)
    rng = np.random.default_rng(seed)
    for _, rows in _icu_stays(out):
        hit_stay = rng.random() < frac_stays
        block = _random_block(rows, hours, rng)
        if not hit_stay or len(block) == 0:
            continue
        before = rows[rows < block[0]]
        for v in variables:
            obs = block[out[v].to_numpy()[block] == out[v].to_numpy()[block]]  # not NaN
            if len(obs) == 0:
                continue
            if mode == "floor":
                rng_v = c.spec(v).get("range")
                if rng_v is None:
                    raise KeyError(f"no plausible range for {v}")
                new = rng_v[0]
            else:
                prev = out[v].to_numpy()[before]
                prev = prev[~np.isnan(prev)]
                if len(prev) == 0:
                    continue
                new = prev[-1]
            out.loc[obs, v] = new
            mask.loc[obs, v] = True
    return _result(out, mask, "sensor_detach", hours=hours, mode=mode, frac_stays=frac_stays,
                   seed=seed, variables=variables)


# ---------------------------------------------------------------------------
# Manual data-entry errors
# ---------------------------------------------------------------------------
def _swap_digits(x: float, rng) -> float:
    s = f"{abs(x):.1f}"
    int_part, dec = s.split(".")
    digits = list(int_part + dec)
    if len(digits) < 2:
        return x
    i = rng.integers(0, len(digits) - 1)
    digits[i], digits[i + 1] = digits[i + 1], digits[i]
    k = len(int_part)
    val = float("".join(digits[:k]) + "." + "".join(digits[k:]))
    return float(np.sign(x) * val) if x != 0 else val


def entry_error(df, frac: float, kind: str = "decimal", variables=None, seed: int = 0,
                cfg=None, **_) -> CorruptionResult:
    """Typing mistakes on manually entered values.

    kind="decimal":    decimal point misplaced (value x10 or /10)
    kind="digit_swap": two neighbouring digits swapped (e.g. 37.2 -> 73.2)
    Default variables: manual entries (temperature, GCS) + labs.
    """
    if kind not in ("decimal", "digit_swap"):
        raise ValueError("kind must be 'decimal' or 'digit_swap'")
    c = _cfg(cfg)
    out, variables, mask, cfg = _prep(df, variables, c.resolve(["manual_entries"]) + c.labs, cfg)
    rng = np.random.default_rng(seed)
    hits = _draw(out, variables, frac, rng, None, cfg)
    for v in variables:
        idx = np.flatnonzero(hits[v])
        vals = out[v].to_numpy()
        if kind == "decimal":
            factor = rng.choice([10.0, 0.1], len(idx))
            vals[idx] = vals[idx] * factor
        else:
            vals[idx] = [_swap_digits(x, rng) for x in vals[idx]]
        out[v] = vals
        mask[v] = hits[v] & (out[v].to_numpy() != df.sort_values(["stay_id", "hour"])[v].to_numpy())
    return _result(out, mask, "entry_error", frac=frac, kind=kind, seed=seed, variables=variables)


def unit_error(df, frac_stays: float, variable: str = "temperature", seed: int = 0,
               cfg=None, **_) -> CorruptionResult:
    """Whole stays recorded in the wrong unit (default: temperature in °F instead of °C)."""
    convert: Dict[str, Callable] = {"temperature": lambda c: c * 9 / 5 + 32}
    out, variables, mask, cfg = _prep(df, [variable], [], cfg)
    rng = np.random.default_rng(seed)
    stays = out["stay_id"].unique()
    bad = stays[rng.random(len(stays)) < frac_stays]
    hit = out["stay_id"].isin(bad).to_numpy() & out[variable].notna().to_numpy()
    out.loc[hit, variable] = convert[variable](out.loc[hit, variable])
    mask[variable] = hit
    return _result(out, mask, "unit_error", frac_stays=frac_stays, seed=seed, variable=variable)


# ---------------------------------------------------------------------------
# Keep flags that are built from readings consistent with the damaged readings
# ---------------------------------------------------------------------------
def sync_flags(before: pd.DataFrame, res: CorruptionResult, cfg: DataConfig) -> CorruptionResult:
    """Inputs with `depends_on` in the config (e.g. arterial_line <- blood_pressure readings,
    gcs_verbal_unscorable <- gcs) are updated where the corruption removed the readings they
    are based on: a flag is kept only if a reading remains in the last `hold_hours` hours.
    Lost flags become 0 (flag kinds) or NaN (others); the change is added to the mask."""
    out = res.data
    before = before.sort_values(["stay_id", "hour"]).reset_index(drop=True)
    for var in [c for c in out.columns if c not in ("stay_id", "hour")]:
        try:
            spec = cfg.spec(var)
        except KeyError:
            continue
        deps = [d for d in cfg.resolve(spec.get("depends_on", [])) if d in out.columns]
        if not deps:
            continue
        hold = int(spec.get("hold_hours", 1))

        def recent(df):
            seen = df[deps].notna().any(axis=1).astype(float)
            return seen.groupby(df["stay_id"]).transform(
                lambda x: x.rolling(hold, min_periods=1).max()).astype(bool).to_numpy()
        lost = recent(before) & ~recent(out) & out[var].notna().to_numpy()
        if spec.get("kind") in ("charted_flag", "active"):
            lost &= out[var].to_numpy() != 0
            new_value = 0.0
        else:
            new_value = np.nan
        if lost.any():
            out[var] = out[var].astype(np.float64)
            out.loc[lost, var] = new_value
            if var not in res.mask:
                res.mask[var] = False
            res.mask[var] = res.mask[var].to_numpy() | lost
    return res


def _synced(fn):
    """Wrap a corruption so flags built from readings follow the damaged readings."""
    import functools

    @functools.wraps(fn)
    def wrapper(df, *args, cfg=None, **kwargs):
        res = fn(df, *args, cfg=cfg, **kwargs)
        return sync_flags(df, res, _cfg(cfg))
    return wrapper


for _name in ["random_missing", "panel_missing", "block_missing", "drop_variables", "drop_variable",
              "gaussian_noise", "spikes", "drift", "sensor_detach", "entry_error", "unit_error"]:
    globals()[_name] = _synced(globals()[_name])


# ---------------------------------------------------------------------------
# Registry / composition
# ---------------------------------------------------------------------------
CORRUPTIONS: Dict[str, Callable[..., CorruptionResult]] = {
    "random_missing": random_missing,
    "panel_missing": panel_missing,
    "block_missing": block_missing,
    "drop_variable": drop_variable,
    "drop_variables": drop_variables,
    "gaussian_noise": gaussian_noise,
    "spikes": spikes,
    "drift": drift,
    "sensor_detach": sensor_detach,
    "entry_error": entry_error,
    "unit_error": unit_error,
}


def apply(df: pd.DataFrame, name: str, **params) -> CorruptionResult:
    return CORRUPTIONS[name](df, **params)


def compose(df: pd.DataFrame, steps: Sequence[tuple], seed: int = 0,
            cfg: Optional[DataConfig] = None) -> CorruptionResult:
    """Apply several corruptions in order; step i uses seed + i. Masks are OR-ed.

    Tip: put missing-data steps before value corruptions, so noise only hits
    values that are still there.
    """
    out = df.sort_values(["stay_id", "hour"]).reset_index(drop=True)
    cols = [v for v in _cfg(cfg).dynamic_variables if v in out.columns]
    total = pd.DataFrame(False, index=out.index, columns=cols)
    for i, (name, params) in enumerate(steps):
        res = apply(out, name, seed=seed + i, cfg=cfg, **params)
        out = res.data
        for c in res.mask.columns:  # e.g. a flag of a group switched off in the config
            if c not in total:
                total[c] = False
        total[res.mask.columns] |= res.mask
    return _result(out, total, "compose", steps=[(n, {k: v for k, v in p.items() if k != "scales"})
                                                 for n, p in steps], seed=seed)
