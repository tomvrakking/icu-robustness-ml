"""Corruption tests on a synthetic hourly table (no MIMIC rows)."""
import numpy as np
import pandas as pd
import pytest

from src.config import load_data_config
from src.corruption import corruptions as C

CFG = load_data_config()


def synthetic_hourly(n_stays=20, n_hours=48, seed=0):
    rng = np.random.default_rng(seed)
    pre = CFG.timing["pre_icu_hours"]
    rows = [(s, hr) for s in range(n_stays) for hr in range(-pre, n_hours)]
    df = pd.DataFrame(rows, columns=["stay_id", "hour"])
    for v in CFG.dynamic_variables:
        x = rng.normal(50, 10, len(df))
        x[rng.random(len(df)) < (0.9 if v in CFG.labs else 0.1)] = np.nan
        df[v] = x.astype(np.float32)
    df.loc[df.hour < 0, CFG.vitals] = np.nan
    return df


@pytest.fixture
def hourly():
    return synthetic_hourly()


@pytest.fixture
def scales(hourly):
    return C.fit_scales(hourly)


def sorted_(df):
    return df.sort_values(["stay_id", "hour"]).reset_index(drop=True)


# ---------------------------------------------------------------- missing data
def test_random_missing_is_fraction_of_observed(hourly):
    res = C.random_missing(hourly, frac=0.3, seed=1)
    for v in ["heart_rate", "lactate"]:
        n_obs = hourly[v].notna().sum()
        assert abs(res.mask[v].sum() / n_obs - 0.3) < 0.05
        assert res.data[v].notna().sum() == n_obs - res.mask[v].sum()


def test_same_seed_same_result_regardless_of_row_order(hourly):
    a = C.random_missing(hourly, frac=0.5, seed=7).data
    b = C.random_missing(hourly.sample(frac=1, random_state=3), frac=0.5, seed=7).data
    pd.testing.assert_frame_equal(a, b)


def test_groups_and_together(hourly):
    res = C.drop_variables(hourly, ["blood_pressure"])
    assert list(res.mask.columns) == ["sbp", "dbp", "map"] and res.data[["sbp", "dbp", "map"]].isna().all().all()
    res = C.random_missing(hourly, frac=0.4, variables=["blood_pressure"], together=["blood_pressure"])
    both = hourly.sbp.notna() & hourly.dbp.notna()
    assert (res.mask.sbp[both] == res.mask.dbp[both]).all()


def test_panel_missing_removes_whole_panel(hourly):
    res = C.panel_missing(hourly, frac=0.5, panels=["blood_count"], seed=0)
    d = sorted_(hourly)
    both = d.wbc.notna() & d.platelets.notna()
    assert res.mask.wbc[both].any()
    assert (res.mask.wbc[both] == res.mask.platelets[both]).all()


def test_block_missing_monitor_only_and_contiguous(hourly):
    res = C.block_missing(hourly, hours=6, seed=0)
    assert set(res.mask.columns) == set(CFG.resolve(["monitor"]))
    hit = res.data[res.mask.heart_rate]
    for _, g in hit.groupby("stay_id"):
        assert g.hour.min() >= 0 and g.hour.max() - g.hour.min() < 6


# ---------------------------------------------------------------- sensor artefacts
def test_value_corruptions_need_train_scales(hourly, scales):
    with pytest.raises(ValueError):
        C.gaussian_noise(hourly, sigma=0.5)
    res = C.spikes(hourly, frac=0.1, magnitude=5, scales=scales, seed=0)
    d = (res.data.heart_rate - sorted_(hourly).heart_rate).abs()[res.mask.heart_rate]
    assert np.allclose(d, 5 * scales["heart_rate"], rtol=1e-4)
    assert res.data.heart_rate.isna().sum() == hourly.heart_rate.isna().sum()


def test_spikes_together_same_hour_same_direction(hourly, scales):
    res = C.spikes(hourly, frac=0.2, scales=scales, variables=["blood_pressure"],
                   together=["blood_pressure"], seed=0)
    d = res.data[["sbp", "dbp"]] - sorted_(hourly)[["sbp", "dbp"]]
    both = res.mask.sbp & res.mask.dbp
    assert both.any() and (np.sign(d.sbp[both]) == np.sign(d.dbp[both])).all()


@pytest.mark.parametrize("mode", ["floor", "freeze"])
def test_sensor_detach(hourly, mode):
    res = C.sensor_detach(hourly, hours=4, variables=["spo2"], mode=mode, seed=0)
    changed = res.data.spo2[res.mask.spo2]
    assert len(changed) > 0 and res.data.spo2.notna().sum() == hourly.spo2.notna().sum()
    if mode == "floor":
        assert (changed == CFG.chart_variables["spo2"]["range"][0]).all()


# ---------------------------------------------------------------- entry errors
def test_entry_error_decimal(hourly):
    res = C.entry_error(hourly, frac=0.2, kind="decimal", variables=["temperature"], seed=0)
    ratio = (res.data.temperature / sorted_(hourly).temperature)[res.mask.temperature]
    assert len(ratio) > 0 and set(np.round(ratio, 4)) <= {0.1, 10.0}


def test_digit_swap():
    rng = np.random.default_rng(0)
    assert C._swap_digits(37.2, rng) in {73.2, 32.7, 37.2}
    assert C._swap_digits(5.0, rng) in {5.0, 0.5}


# ---------------------------------------------------------------- compose / save
def test_compose_and_save(hourly, scales, tmp_path):
    res = C.compose(hourly, [("random_missing", {"frac": 0.3}),
                             ("gaussian_noise", {"sigma": 0.2, "scales": scales})], seed=0)
    res.save(tmp_path / "c")
    cells = pd.read_parquet(tmp_path / "c" / "cells.parquet")
    assert len(cells) == res.mask.to_numpy().sum()
    assert "scales" not in (tmp_path / "c" / "params.json").read_text()
