"""Corruptions of the hourly table, applied before feature extraction.

Sizes are in units of the training std of each variable (fit_scales). Missing fractions
are fractions of the observed values. `variables` and `together` accept group names
from configs/data.yaml. Each function returns the corrupted table and a mask of the
changed cells.

New corruptions: @register_corruption("<name>") here or in src/corruption/plugins/<name>.py
(docs/adding-a-corruption.md), then an experiment in configs/robustness.yaml.
"""
from __future__ import annotations

import functools
import importlib
import json
import pkgutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Optional, Sequence

import numpy as np
import pandas as pd

from src.config import DataConfig, load_data_config


@dataclass
class CorruptionResult:
    data: pd.DataFrame
    mask: pd.DataFrame  # True = cell changed
    name: str
    params: dict = field(default_factory=dict)

    def save(self, path: Path) -> None:
        """Saves the changed cells and the parameters (no values)."""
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


def _cfg(cfg: Optional[DataConfig]) -> DataConfig:
    return cfg if cfg is not None else load_data_config()


def fit_scales(train_hourly: pd.DataFrame, variables: Optional[Sequence[str]] = None,
               cfg: Optional[DataConfig] = None) -> dict:
    """Std of each variable on the training split."""
    if variables is None:
        variables = [v for v in _cfg(cfg).dynamic_variables if v in train_hourly]
    return {v: float(train_hourly[v].std()) for v in variables}


def _prep(df: pd.DataFrame, variables, default, cfg):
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
    """Observed cells to hit. Variables of a `together` group share the same draw."""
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
    """Row positions of the ICU hours of each stay."""
    icu = np.flatnonzero(out["hour"].to_numpy() >= 0)
    for sid, pos in out.iloc[icu].groupby("stay_id").indices.items():
        yield sid, icu[pos]


def _stay_blocks(out, hours: int, frac_stays: float, rng) -> np.ndarray:
    """True on one random block of `hours` ICU hours in each stay hit (a share `frac_stays`)."""
    in_block = np.zeros(len(out), dtype=bool)
    for _, rows in _icu_stays(out):
        hit_stay = rng.random() < frac_stays
        block = _random_block(rows, hours, rng)
        if hit_stay:
            in_block[block] = True
    return in_block


def _result(out, mask, name, **params) -> CorruptionResult:
    return CorruptionResult(out, mask, name, params)


# helpers for corruptions written elsewhere (plugins)
prepare, draw_cells, make_result, data_config = _prep, _draw, _result, _cfg

CORRUPTIONS: Dict[str, Callable[..., CorruptionResult]] = {}


def _synced(fn):
    @functools.wraps(fn)
    def wrapper(df, *args, cfg=None, **kwargs):
        res = fn(df, *args, cfg=cfg, **kwargs)
        return sync_flags(df, res, _cfg(cfg))
    return wrapper


def register_corruption(name: str):
    """Function decorator: makes a corruption available as `name` (apply, compose and
    configs/robustness.yaml). The function takes the hourly table, its parameters, `seed`
    and `cfg`, and returns a CorruptionResult; inputs built from readings (e.g.
    arterial_line) are then updated by sync_flags automatically."""
    def wrap(fn):
        if name in CORRUPTIONS:
            raise ValueError(f"corruption {name!r} is already registered")
        CORRUPTIONS[name] = _synced(fn)
        return CORRUPTIONS[name]
    return wrap


# Missing data

@register_corruption("random_missing")
def random_missing(df, frac: float, variables=None, together=None, seed: int = 0,
                   cfg=None, **_) -> CorruptionResult:
    """Removes a fraction `frac` of the observed values at random."""
    out, variables, mask, cfg = _prep(df, variables, _cfg(cfg).measured_variables, cfg)
    hits = _draw(out, variables, frac, np.random.default_rng(seed), together, cfg)
    for v in variables:
        out.loc[hits[v], v] = np.nan
        mask[v] = hits[v]
    return _result(out, mask, "random_missing", frac=frac, together=together, seed=seed,
                   variables=variables)


@register_corruption("panel_missing")
def panel_missing(df, frac: float, panels=("chemistry_panel", "blood_count"), seed: int = 0,
                  cfg=None, **_) -> CorruptionResult:
    """All tests of a lab panel go missing together."""
    res = random_missing(df, frac, variables=list(panels), together=list(panels), seed=seed,
                         cfg=cfg)
    res.name, res.params["panels"] = "panel_missing", list(panels)
    return res


@register_corruption("block_missing")
def block_missing(df, hours: int, variables=None, frac_stays: float = 1.0, seed: int = 0,
                  cfg=None, **_) -> CorruptionResult:
    """Monitor disconnected: `hours` consecutive hours of monitor vitals are lost."""
    c = _cfg(cfg)
    out, variables, mask, cfg = _prep(df, variables, c.resolve(["monitor"]), cfg)
    in_block = _stay_blocks(out, hours, frac_stays, np.random.default_rng(seed))
    for v in variables:
        hit = in_block & out[v].notna().to_numpy()
        out.loc[hit, v] = np.nan
        mask[v] = hit
    return _result(out, mask, "block_missing", hours=hours, frac_stays=frac_stays, seed=seed,
                   variables=variables)


@register_corruption("drop_variables")
def drop_variables(df, variables: Sequence[str], seed: int = 0, cfg=None, **_) -> CorruptionResult:
    """Removes whole variables or groups."""
    out, variables, mask, cfg = _prep(df, variables, [], cfg)
    for v in variables:
        mask[v] = out[v].notna().to_numpy()
        out[v] = np.nan
    return _result(out, mask, "drop_variables", variables=variables)


# Sensor artefacts

@register_corruption("gaussian_noise")
def gaussian_noise(df, sigma: float, scales: dict = None, variables=None, seed: int = 0,
                   cfg=None, **_) -> CorruptionResult:
    """Adds N(0, (sigma * std)^2) to every observed value."""
    out, variables, mask, cfg = _prep(df, variables, _cfg(cfg).measured_variables, cfg)
    scales = _need_scales(scales, variables)
    rng = np.random.default_rng(seed)
    for v in variables:
        obs = out[v].notna().to_numpy()
        noise = rng.normal(0.0, sigma * scales[v], len(out))
        out.loc[obs, v] += noise[obs]
        mask[v] = obs
    return _result(out, mask, "gaussian_noise", sigma=sigma, seed=seed, variables=variables)


@register_corruption("spikes")
def spikes(df, frac: float, magnitude: float = 5.0, scales: dict = None, variables=None,
           together=None, seed: int = 0, cfg=None, **_) -> CorruptionResult:
    """Adds +/- magnitude * std to a fraction `frac` of the observed values.
    Variables in `together` jump at the same hour in the same direction."""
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


@register_corruption("drift")
def drift(df, slope: float, scales: dict = None, variables=None, frac_stays: float = 1.0,
          seed: int = 0, cfg=None, **_) -> CorruptionResult:
    """From a random hour on, adds slope * std per hour."""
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


@register_corruption("sensor_detach")
def sensor_detach(df, hours: int, variables=("spo2", "heart_rate"), mode: str = "floor",
                  frac_stays: float = 1.0, seed: int = 0, cfg=None, **_) -> CorruptionResult:
    """Detached sensor: values go to the bottom of the range ("floor") or repeat the
    last reading ("freeze")."""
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


# Manual entry errors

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


@register_corruption("entry_error")
def entry_error(df, frac: float, kind: str = "decimal", variables=None, seed: int = 0,
                cfg=None, **_) -> CorruptionResult:
    """Typing errors: misplaced decimal point (x10 or /10) or two swapped digits."""
    if kind not in ("decimal", "digit_swap"):
        raise ValueError("kind must be 'decimal' or 'digit_swap'")
    c = _cfg(cfg)
    out, variables, mask, cfg = _prep(df, variables, c.resolve(["manual_entries"]) + c.labs, cfg)
    rng = np.random.default_rng(seed)
    hits = _draw(out, variables, frac, rng, None, cfg)
    for v in variables:
        idx = np.flatnonzero(hits[v])
        vals = out[v].to_numpy(copy=True)
        if kind == "decimal":
            factor = rng.choice([10.0, 0.1], len(idx))
            vals[idx] = vals[idx] * factor
        else:
            vals[idx] = [_swap_digits(x, rng) for x in vals[idx]]
        out[v] = vals
        mask[v] = hits[v] & (out[v].to_numpy() != df.sort_values(["stay_id", "hour"])[v].to_numpy())
    return _result(out, mask, "entry_error", frac=frac, kind=kind, seed=seed, variables=variables)


@register_corruption("unit_error")
def unit_error(df, frac_stays: float, variable: str = "temperature", seed: int = 0,
               cfg=None, **_) -> CorruptionResult:
    """Whole stays recorded in the wrong unit (temperature in F instead of C)."""
    convert: Dict[str, Callable] = {"temperature": lambda c: c * 9 / 5 + 32}
    out, variables, mask, cfg = _prep(df, [variable], [], cfg)
    rng = np.random.default_rng(seed)
    stays = out["stay_id"].unique()
    bad = stays[rng.random(len(stays)) < frac_stays]
    hit = out["stay_id"].isin(bad).to_numpy() & out[variable].notna().to_numpy()
    out.loc[hit, variable] = convert[variable](out.loc[hit, variable])
    mask[variable] = hit
    return _result(out, mask, "unit_error", frac_stays=frac_stays, seed=seed, variable=variable)


# Clinical scenarios (closer to what goes wrong on a ward)

@register_corruption("lab_gap")
def lab_gap(df, hours: int, frac_stays: float = 1.0, variables=None, seed: int = 0, cfg=None,
            **_) -> CorruptionResult:
    """No lab results for `hours` consecutive ICU hours (lab down, samples lost): every lab
    value in one random block per stay is removed."""
    c = _cfg(cfg)
    res = block_missing.__wrapped__(df, hours, variables=variables or c.labs,
                                    frac_stays=frac_stays, seed=seed, cfg=cfg)
    res.name = "lab_gap"
    return res


@register_corruption("delayed_labs")
def delayed_labs(df, hours: int, frac: float = 1.0, variables=None, seed: int = 0, cfg=None,
                 **_) -> CorruptionResult:
    """Lab results reach the system `hours` hours late (busy lab, message queue): a fraction
    `frac` of the observed lab values move `hours` bins later in the same stay. A value
    pushed past the end of the stay is lost; if the later bin already has a value of the
    same test, the two are averaged (as the hourly table would)."""
    c = _cfg(cfg)
    out, variables, mask, cfg = _prep(df, variables, c.labs, cfg)
    if hours <= 0 or frac <= 0:
        return _result(out, mask, "delayed_labs", hours=hours, frac=frac, seed=seed,
                       variables=variables)
    rng = np.random.default_rng(seed)
    hits = _draw(out, variables, frac, rng, None, cfg)
    sid = out["stay_id"].to_numpy()
    n = len(out)
    src_all = np.arange(n)
    dst_all = src_all + hours
    same_stay = np.zeros(n, dtype=bool)
    ok = dst_all < n
    same_stay[ok] = sid[dst_all[ok]] == sid[src_all[ok]]
    for v in variables:
        vals = out[v].to_numpy(copy=True)
        moving = hits[v]
        src = np.flatnonzero(moving)
        keep = same_stay[src]
        moved_vals = vals[src[keep]]
        dst = src[keep] + hours
        vals[src] = np.nan                       # gone from where it was measured
        changed = moving.copy()
        old = vals[dst]
        vals[dst] = np.where(np.isnan(old), moved_vals, (old + moved_vals) / 2)
        changed[dst] = True
        out[v] = vals
        mask[v] = changed
    return _result(out, mask, "delayed_labs", hours=hours, frac=frac, seed=seed,
                   variables=variables)


BP = ["sbp", "dbp", "map"]


@register_corruption("arterial_artifact")
def arterial_artifact(df, kind: str = "flush", hours: int = 1, offset: float = 20.0,
                      frac_stays: float = 1.0, variables=None, seed: int = 0, cfg=None,
                      **_) -> CorruptionResult:
    """Arterial line problems on the blood pressures, in one random block per stay.
    flush: the line is flushed and the monitor records very high pressures (85-100 % of the
    plausible maximum, so they stay inside the ranges). offset: the transducer is at the
    wrong height or badly zeroed, every pressure is off by `offset` mmHg (sign drawn per
    stay) for `hours` hours. Applies to every stay: the table does not tell cuff and
    arterial readings apart."""
    if kind not in ("flush", "offset"):
        raise ValueError("kind must be 'flush' or 'offset'")
    c = _cfg(cfg)
    out, variables, mask, cfg = _prep(df, variables or [v for v in BP if v in df.columns], [], cfg)
    rng = np.random.default_rng(seed)
    for _, rows in _icu_stays(out):
        hit_stay = rng.random() < frac_stays
        block = _random_block(rows, hours, rng)
        sign = rng.choice([-1.0, 1.0])
        if not hit_stay or len(block) == 0:
            continue
        for v in variables:
            obs = block[~np.isnan(out[v].to_numpy()[block])]
            if len(obs) == 0:
                continue
            if kind == "flush":
                hi = c.spec(v)["range"][1]
                new = hi * rng.uniform(0.85, 1.0, len(obs))
            else:
                new = out[v].to_numpy()[obs] + sign * offset
            out.loc[obs, v] = new
            mask.loc[obs, v] = True
    return _result(out, mask, "arterial_artifact", kind=kind, hours=hours, offset=offset,
                   frac_stays=frac_stays, seed=seed, variables=variables)


@register_corruption("electrical_interference")
def electrical_interference(df, magnitude: float, hours: int = 1, scales: dict = None,
                            variables=None, frac_stays: float = 1.0, seed: int = 0, cfg=None,
                            **_) -> CorruptionResult:
    """Electrical interference (e.g. electrosurgery or a nearby device): for `hours` hours in
    one random block per stay, every monitor signal recorded at the same time is disturbed
    by N(0, (magnitude * std)^2), all channels together."""
    c = _cfg(cfg)
    out, variables, mask, cfg = _prep(df, variables, c.resolve(["monitor"]), cfg)
    scales = _need_scales(scales, variables)
    rng = np.random.default_rng(seed)
    in_block = _stay_blocks(out, hours, frac_stays, rng)
    for v in variables:
        hit = in_block & out[v].notna().to_numpy()
        out.loc[hit, v] += rng.normal(0.0, magnitude * scales[v], int(hit.sum()))
        mask[v] = hit
    return _result(out, mask, "electrical_interference", magnitude=magnitude, hours=hours,
                   frac_stays=frac_stays, seed=seed, variables=variables)


@register_corruption("night_missing")
def night_missing(df, frac: float, clock: dict = None, night=(0, 6), variables=None,
                  seed: int = 0, cfg=None, **_) -> CorruptionResult:
    """Fewer measurements at night (fewer staff, patients left to sleep): a fraction `frac` of
    the observed values recorded between night[0] and night[1] o'clock are removed.
    `clock` maps stay_id -> clock hour of ICU admission (0-24, e.g. from stays.intime;
    MIMIC keeps the time of day when it shifts dates)."""
    if clock is None:
        raise ValueError("pass clock={stay_id: admission hour of day}")
    c = _cfg(cfg)
    out, variables, mask, cfg = _prep(df, variables, c.measured_variables, cfg)
    start = out["stay_id"].map(clock).to_numpy(dtype=float)
    if np.isnan(start).any():
        raise KeyError("clock is missing some stays")
    hod = np.mod(start + out["hour"].to_numpy(), 24)
    lo, hi = night
    at_night = (hod >= lo) & (hod < hi) if lo < hi else (hod >= lo) | (hod < hi)
    hits = _draw(out, variables, frac, np.random.default_rng(seed), None, cfg)
    for v in variables:
        hit = hits[v] & at_night
        out.loc[hit, v] = np.nan
        mask[v] = hit
    return _result(out, mask, "night_missing", frac=frac, night=list(night), seed=seed,
                   variables=variables)


# models scored after the plausibility filter are reported as "<model>+filter"
FILTERED = "+filter"


def plausibility_filter(df, cfg=None, variables=None):
    """Test-time cleaning, as a simple monitoring system would do: values outside the
    configured plausible `range` are set to missing. Returns (table, number removed).
    The training data already went through the same rule when the dataset was built."""
    c = _cfg(cfg)
    out = df.copy()
    removed = 0
    for v in variables or [x for x in c.dynamic_variables if x in df.columns]:
        try:
            r = c.spec(v).get("range")
        except KeyError:
            continue
        if not r:
            continue
        x = out[v].to_numpy(dtype=float)
        bad = ~np.isnan(x) & ((x < r[0]) | (x > r[1]))
        if bad.any():
            x = x.copy()
            x[bad] = np.nan
            out[v] = x
            removed += int(bad.sum())
    return out, removed


def _seen_recently(df: pd.DataFrame, deps: list, hold: int) -> np.ndarray:
    """True where one of `deps` was measured in the last `hold` hours of the stay."""
    seen = df[deps].notna().any(axis=1).astype(float)
    return seen.groupby(df["stay_id"]).transform(
        lambda x: x.rolling(hold, min_periods=1).max()).astype(bool).to_numpy()


def sync_flags(before: pd.DataFrame, res: CorruptionResult, cfg: DataConfig) -> CorruptionResult:
    """Updates inputs with `depends_on` (e.g. arterial_line) when the readings they come
    from were removed."""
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
        lost = (_seen_recently(before, deps, hold) & ~_seen_recently(out, deps, hold)
                & out[var].notna().to_numpy())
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


def apply(df: pd.DataFrame, name: str, **params) -> CorruptionResult:
    if name not in CORRUPTIONS:
        raise KeyError(f"no corruption {name!r}; registered: {', '.join(sorted(CORRUPTIONS))} "
                       "(see docs/adding-a-corruption.md)")
    return CORRUPTIONS[name](df, **params)


def compose(df: pd.DataFrame, steps: Sequence[tuple], seed: int = 0,
            cfg: Optional[DataConfig] = None) -> CorruptionResult:
    """Applies several corruptions in order (step i uses seed + i)."""
    out = df.sort_values(["stay_id", "hour"]).reset_index(drop=True)
    cols = [v for v in _cfg(cfg).dynamic_variables if v in out.columns]
    total = pd.DataFrame(False, index=out.index, columns=cols)
    for i, (name, params) in enumerate(steps):
        res = apply(out, name, seed=seed + i, cfg=cfg, **params)
        out = res.data
        for c in res.mask.columns:
            if c not in total:
                total[c] = False
        total[res.mask.columns] |= res.mask
    return _result(out, total, "compose", steps=[(n, {k: v for k, v in p.items() if k != "scales"})
                                                 for n, p in steps], seed=seed)


def _load_plugins() -> None:
    """Imports every module of src/corruption/plugins (except _*.py) so they register."""
    from src.corruption import plugins
    for m in pkgutil.iter_modules(plugins.__path__):
        if not m.name.startswith("_"):
            importlib.import_module(f"src.corruption.plugins.{m.name}")


_load_plugins()
