"""Labs kept visible in the hourly grid, on invented data."""
import numpy as np
import pandas as pd
import pytest

from src.features.hold import hold_values, lab_hold
from src.features.summary import build_features, feature_names
from tests.helpers import S, keys_of, toy


def grid(values, stay=1, first=-2):
    return pd.DataFrame({"stay_id": stay, "hour": np.arange(first, first + len(values)),
                         "lab": np.array(values, dtype=np.float32)})


def test_value_stays_for_the_hold_then_disappears():
    h = grid([np.nan, 2.0] + [np.nan] * 10 + [5.0, np.nan])
    out = hold_values(h, {"lab": 8})["lab"].to_numpy()
    assert np.isnan(out[0])                       # nothing before the first value
    assert (out[1:9] == 2.0).all()                # measured hour + 7 more = 8 h
    assert np.isnan(out[9:12]).all()
    assert out[12] == 5.0 and out[13] == 5.0      # a new value replaces it


def test_no_limit_and_stays_are_separate():
    h = pd.concat([grid([1.0, np.nan, np.nan], stay=1), grid([np.nan, 3.0], stay=2)])
    out = hold_values(h, {"lab": 0})
    assert list(out.loc[out.stay_id == 1, "lab"]) == [1, 1, 1]
    assert np.isnan(out.loc[out.stay_id == 2, "lab"].iloc[0])   # not carried into stay 2


def test_hours_are_used_not_rows():
    h = grid([4.0, np.nan, np.nan]).iloc[[0, 2]]  # hour -1 missing from the table
    assert hold_values(h, {"lab": 2})["lab"].isna().iloc[1]


def test_future_values_do_not_change_the_past():
    h = grid([1.0] + [np.nan] * 12)
    later = h.copy()
    later.loc[later.hour >= 5, "lab"] = 9.0
    a, b = hold_values(h, {"lab": 8}), hold_values(later, {"lab": 8})
    pd.testing.assert_frame_equal(a[a.hour < 5], b[b.hour < 5])


def test_a_removed_value_also_disappears_from_the_next_hours():
    h = grid([np.nan, 2.0] + [np.nan] * 5)
    corrupted = h.assign(lab=np.nan)             # e.g. removed by random_missing
    assert hold_values(corrupted, {"lab": 8})["lab"].isna().all()


@pytest.mark.parametrize("hours", [1, 3, 8])
def test_grid_matches_the_held_last_value_feature(hours):
    h = toy(seed=3).rename(columns={"hr": "lab"})
    keys = keys_of(h)
    s = {**S, "full_history": True}
    names = feature_names(["lab"], s)
    X = pd.DataFrame(build_features(h, keys, ["lab"], s, hold_hours={"lab": hours}), columns=names)
    filled = hold_values(h, {"lab": hours}).set_index(["stay_id", "hour"])["lab"]
    before = filled.reindex(pd.MultiIndex.from_arrays([keys.stay_id, keys.pred_hour - 1]))
    np.testing.assert_allclose(before.to_numpy(), X["lab__last"].to_numpy(), equal_nan=True)


def test_lab_hold_only_for_labs():
    assert lab_hold(["hr", "lactate"], ["lactate", "sodium"], 8) == {"lactate": 8}
    assert lab_hold(["lactate"], ["lactate"], None) == {}


def test_featurizer_grid_holds_labs_only(tmp_path):
    from src.data.dataset import Dataset
    from src.features.featurizer import Featurizer
    from tests.helpers import MCFG, write_dataset
    ds = Dataset(write_dataset(tmp_path / "d", n=10))
    ds.hourly.loc[ds.hourly.hour == 2, "lactate"] = 3.0
    feat = Featurizer(ds, {**MCFG["features"], "grid_lab_hold_hours": 8}, 50)
    g = feat.grid(ds.hourly).set_index(["stay_id", "hour"])
    assert (g.xs(0)["lactate"].loc[2:9] == 3.0).all() and np.isnan(g.xs(0)["lactate"].loc[10])
    pd.testing.assert_series_equal(g["map"], ds.hourly.set_index(["stay_id", "hour"])["map"])


def test_featurizer_grid_off_by_default(tmp_path):
    from src.data.dataset import Dataset
    from src.features.featurizer import Featurizer
    from tests.helpers import MCFG, write_dataset
    assert MCFG["features"]["grid_lab_hold_hours"] is None and MCFG["features"]["lab_hold_hours"] == 8
    ds = Dataset(write_dataset(tmp_path / "d", n=10))
    g = Featurizer(ds, MCFG["features"], 50).grid(ds.hourly)
    pd.testing.assert_frame_equal(g, ds.hourly.sort_values(["stay_id", "hour"]).reset_index(drop=True))
