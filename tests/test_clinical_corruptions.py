"""Clinical corruption scenarios and the plausibility filter. Invented data only."""
import numpy as np
import pandas as pd
import pytest

from src.config import load_data_config
from src.corruption.corruptions import CORRUPTIONS, apply, fit_scales, plausibility_filter

CFG = load_data_config()


def table(n_stays=3, hours=30, seed=0):
    """Dense hourly table: monitor values every hour, labs every 6 h."""
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(n_stays):
        for h in range(-2, hours):
            r = {"stay_id": s, "hour": h, "heart_rate": 80 + rng.normal(0, 5),
                 "sbp": 120 + rng.normal(0, 5), "dbp": 70 + rng.normal(0, 3),
                 "map": 85 + rng.normal(0, 3), "spo2": 96.0, "resp_rate": 16.0,
                 "temperature": 37.0, "lactate": np.nan, "sodium": np.nan}
            if h % 6 == 0:
                r["lactate"], r["sodium"] = 1.0 + h / 100, 140.0 + h
            rows.append(r)
    df = pd.DataFrame(rows)
    for v in CFG.dynamic_variables:
        if v not in df:
            df[v] = np.nan
    return df


def test_new_scenarios_are_registered():
    for name in ["lab_gap", "delayed_labs", "arterial_artifact", "electrical_interference",
                 "night_missing"]:
        assert name in CORRUPTIONS


def test_delayed_labs_move_values_later_in_the_same_stay():
    df = table()
    res = apply(df, "delayed_labs", hours=2, frac=1.0, cfg=CFG)
    d = res.data
    s0 = d[d.stay_id == 0].set_index("hour")
    o0 = df[df.stay_id == 0].set_index("hour")
    assert np.isnan(s0.loc[6, "sodium"]) and s0.loc[8, "sodium"] == o0.loc[6, "sodium"]
    assert np.isnan(s0.loc[0, "lactate"]) and s0.loc[2, "lactate"] == o0.loc[0, "lactate"]
    # monitor values untouched
    pd.testing.assert_series_equal(d["heart_rate"], df.sort_values(["stay_id", "hour"])
                                   .reset_index(drop=True)["heart_rate"])
    assert res.mask["sodium"].sum() > 0 and "heart_rate" not in res.mask


def test_delayed_labs_lose_values_past_the_end_and_average_collisions():
    df = pd.DataFrame({"stay_id": [0] * 5 + [1] * 5, "hour": list(range(5)) * 2,
                       "sodium": [140, np.nan, 150, np.nan, 160, 130, np.nan, np.nan, np.nan, 135]})
    for v in CFG.dynamic_variables:
        if v not in df:
            df[v] = np.nan
    d = apply(df, "delayed_labs", hours=2, frac=1.0, variables=["sodium"], cfg=CFG).data
    s0 = d[d.stay_id == 0]["sodium"].tolist()
    # 140 -> hour 2, 150 -> hour 4 (collides with 160, which itself is pushed out of the stay)
    assert np.isnan(s0[0]) and s0[2] == 140 and s0[4] == 150
    s1 = d[d.stay_id == 1]["sodium"].tolist()
    assert s1[2] == 130 and np.isnan(s1[4])  # 135 at the last hour is lost, never crosses stays
    df2 = df.copy()
    df2.loc[2, "sodium"] = np.nan
    df2.loc[3, "sodium"] = 100.0
    d2 = apply(df2, "delayed_labs", hours=1, frac=1.0, variables=["sodium"], cfg=CFG).data
    # hour 3 (100) moves to hour 4 where 160 also left -> 100; nothing collides here
    assert d2[d2.stay_id == 0]["sodium"].tolist()[4] == 100


def test_delayed_labs_average_when_target_keeps_its_own_value():
    df = pd.DataFrame({"stay_id": 0, "hour": range(4), "sodium": [140.0, np.nan, 150.0, np.nan]})
    for v in CFG.dynamic_variables:
        if v not in df:
            df[v] = np.nan
    res = apply(df, "delayed_labs", hours=2, frac=0.5, variables=["sodium"], seed=3, cfg=CFG)
    vals = res.data["sodium"].tolist()
    # whatever was drawn, values stay in the stay and the total information is kept or averaged
    assert all(np.isnan(v) or 140 <= v <= 150 for v in vals)


def test_level_zero_changes_nothing():
    df = table()
    sc = fit_scales(df, cfg=CFG)
    base = df.sort_values(["stay_id", "hour"]).reset_index(drop=True)
    for name, kw in [("delayed_labs", {"hours": 0}), ("lab_gap", {"hours": 0}),
                     ("arterial_artifact", {"kind": "offset", "offset": 0.0}),
                     ("arterial_artifact", {"kind": "flush", "frac_stays": 0.0}),
                     ("electrical_interference", {"magnitude": 0.0, "scales": sc}),
                     ("night_missing", {"frac": 0.0, "clock": {0: 0, 1: 0, 2: 0}})]:
        out = apply(df, name, cfg=CFG, **kw).data
        cols = [c for c in base.columns if c in out]
        pd.testing.assert_frame_equal(out[cols], base[cols], check_dtype=False)


def test_lab_gap_removes_only_labs_in_one_block():
    df = table(hours=60)
    res = apply(df, "lab_gap", hours=24, cfg=CFG)
    assert set(res.mask.columns) >= {"lactate", "sodium"} and "heart_rate" not in res.mask
    for s, g in res.data.groupby("stay_id"):
        lost = df[df.stay_id == s]["sodium"].notna().to_numpy() & g["sodium"].isna().to_numpy()
        h = g["hour"].to_numpy()[lost]
        assert len(h) >= 3 and h.max() - h.min() < 24 and (h >= 0).all()


def test_arterial_flush_and_offset():
    df = table()
    res = apply(df, "arterial_artifact", kind="flush", hours=2, cfg=CFG)
    hit = res.mask["sbp"].to_numpy()
    assert hit.sum() == 2 * 3                                        # 2 h in each of 3 stays
    lo, hi = CFG.spec("sbp")["range"]
    assert (res.data.loc[hit, "sbp"] >= 0.85 * hi).all() and (res.data["sbp"] <= hi).all()
    res = apply(df, "arterial_artifact", kind="offset", hours=6, offset=20, cfg=CFG)
    base = df.sort_values(["stay_id", "hour"]).reset_index(drop=True)
    diff = (res.data["map"] - base["map"])[res.mask["map"]]
    assert np.allclose(np.abs(diff), 20) and len(diff) == 18
    with pytest.raises(ValueError):
        apply(df, "arterial_artifact", kind="wobble", cfg=CFG)


def test_interference_hits_all_monitor_channels_at_the_same_hours():
    df = table()
    res = apply(df, "electrical_interference", magnitude=5, hours=2,
                scales=fit_scales(df, cfg=CFG), cfg=CFG)
    m = res.mask
    assert (m["heart_rate"] == m["spo2"]).all() and (m["sbp"] == m["resp_rate"]).all()
    assert m["heart_rate"].sum() == 6 and "lactate" not in m


def test_night_missing_only_at_night():
    df = table(hours=48)
    clock = {0: 0.0, 1: 12.0, 2: 22.5}
    res = apply(df, "night_missing", frac=1.0, clock=clock, cfg=CFG)
    d = res.data
    hod = np.mod(d["stay_id"].map(clock) + d["hour"], 24)
    hit = res.mask["heart_rate"].to_numpy()
    assert hit.any() and ((hod[hit] >= 0) & (hod[hit] < 6)).all()
    assert d.loc[(hod >= 6).to_numpy(), "heart_rate"].notna().all()
    with pytest.raises(ValueError):
        apply(df, "night_missing", frac=0.5, cfg=CFG)


def test_plausibility_filter_removes_only_impossible_values():
    df = table()
    df.loc[3, "heart_rate"] = -40.0        # impossible
    df.loc[4, "heart_rate"] = 299.0        # extreme but inside [0, 300]
    df.loc[5, "temperature"] = 98.6        # Fahrenheit by mistake -> outside [25, 45]
    out, n = plausibility_filter(df, CFG)
    assert n == 2 and np.isnan(out.loc[3, "heart_rate"]) and out.loc[4, "heart_rate"] == 299
    assert np.isnan(out.loc[5, "temperature"])
    assert df.loc[3, "heart_rate"] == -40  # input not modified
