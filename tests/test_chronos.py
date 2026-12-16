"""Chronos-3 features with a stand-in encoder (no torch, no download). Invented data only."""
import copy

import joblib
import numpy as np
import pandas as pd
import pytest

from src.evaluation import robustness
from src.evaluation.leakage_checks import future_blanked
from src.features import chronos
from src.features.chronos import ChronosFeaturizer, windows
from src.data.dataset import Dataset
from src.features.featurizer import make_featurizer
from src.models.train import run

from tests.helpers import keys_of, small, toy, write_dataset


def fake_encoder(c):
    """Per series: mean, SD, last value, count, and the mean over its window's series (so the
    series of a window must be batched together)."""
    def encode(context, group):
        with np.errstate(all="ignore"):
            mean, sd = np.nanmean(context, axis=1), np.nanstd(context, axis=1)
        last = np.array([x[~np.isnan(x)][-1] for x in context])
        count = (~np.isnan(context)).sum(axis=1).astype(float)
        shared = pd.Series(mean).groupby(group).transform("mean").to_numpy()
        return np.column_stack([mean, sd, last, count, shared]).astype(np.float32), mean, sd
    return encode


@pytest.fixture(autouse=True)
def no_torch(monkeypatch):
    monkeypatch.setattr(chronos, "torch_encoder", fake_encoder)
    chronos._CACHES.clear()


def config(kind="chronos", **c):
    m = small()
    m["features"]["kind"] = kind
    m["chronos"].update({"context_hours": 16, "components": 3, "pca_rows": 500,
                         "batch_series": 128, "slice_rows": 300, **c})
    return m


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    path = write_dataset(tmp_path_factory.mktemp("c") / "data")
    h = pd.read_parquet(path / "hourly.parquet")
    rng = np.random.default_rng(1)
    h["heart_rate"] = np.where(rng.random(len(h)) < 0.5, 90 + h["map"].fillna(85) / 10, np.nan)
    h.to_parquet(path / "hourly.parquet", index=False)
    return path


def test_windows_hold_the_bins_before_t():
    h = toy().sort_values(["stay_id", "hour"]).reset_index(drop=True)
    keys = keys_of(h)
    from src.features.summary import prediction_rows
    first, last, _, _, _ = prediction_rows(h, keys)
    w = windows(h[["hr"]].to_numpy(np.float32), first, last, 6)
    for i, k in keys.iterrows():
        past = h[(h.stay_id == k.stay_id) & (h.hour < k.pred_hour) & (h.hour >= k.pred_hour - 6)]
        want = np.r_[np.full(6 - len(past), np.nan), past.hr]
        np.testing.assert_array_equal(w[i, 0], want.astype(np.float32))


def test_no_leakage_and_the_last_hour_counts(data):
    ds = Dataset(data)
    feat = make_featurizer(ds, config())
    assert future_blanked(ds, feat, n_stays=40) == 0
    rows = ds.rows("vaso_4h", "val").iloc[:50]
    before = feat(ds.hourly, ds.static, rows)
    h = ds.hourly.copy()
    T = h["stay_id"].map(rows.drop_duplicates("stay_id").set_index("stay_id")["pred_hour"])
    h.loc[h["hour"] == T - 1, "map"] = 500.0
    first = ~rows["stay_id"].duplicated().to_numpy()
    assert not np.allclose(feat(h, ds.static, rows)[first], before[first], equal_nan=True)


def test_batching_and_cache_do_not_change_the_features(data):
    ds = Dataset(data)
    rows = ds.rows("vaso_4h", "val")
    with pytest.raises(ValueError, match="batch_series"):
        make_featurizer(ds, config(batch_series=3))
    big = make_featurizer(ds, config())
    X = big(ds.hourly, ds.static, rows)
    assert np.array_equal(X, big(ds.hourly, ds.static, rows), equal_nan=True)  # from the cache
    chronos._CACHES.clear()
    tiny = make_featurizer(ds, config(batch_series=len(ds.variables), slice_rows=7))
    # equal up to float32 rounding: the PCA product depends a little on the batch size (macOS)
    np.testing.assert_allclose(tiny(ds.hourly, ds.static, rows), X, rtol=1e-5, atol=1e-5)
    names = pd.Series(big.names)
    assert X[:, names.str.startswith("map__").to_numpy()].shape[1] == 3 + 2
    never = names.str.startswith("lactate__").to_numpy()
    assert np.isnan(X[:, never]).all()


def test_settings_tell_robustness_the_window(data):
    ds = Dataset(data)
    feat = make_featurizer(ds, config())
    assert feat.settings["full_history"] is False and feat.settings["window_hours"] == 16
    both = make_featurizer(ds, config("both"))
    assert both.settings["full_history"] is True
    assert len(both.names) == len(both.summary.names) + len(both.chronos_names)
    X = both(ds.hourly, ds.static, ds.rows("vaso_4h", "val"))
    np.testing.assert_array_equal(X[:, :len(both.summary.names)],
                                  both.summary(ds.hourly, ds.static, ds.rows("vaso_4h", "val")))


@pytest.fixture(scope="module")
def trained(data, tmp_path_factory):
    out = tmp_path_factory.mktemp("res")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(chronos, "torch_encoder", fake_encoder)
        run(Dataset(data), config(), out, ["lr", "lightgbm", "ebm"], ["vaso_4h", "mortality_24h"],
            False)
    return out


def test_bundle_reloads_without_the_model_and_predicts_the_same(data, trained):
    ds = Dataset(data)
    b = joblib.load(trained / "vaso_4h" / "lr" / "bundle.joblib")
    assert getattr(b["featurizer"], "_encode", None) is None
    rows = ds.rows("vaso_4h", "val")
    chronos._CACHES.clear()
    p = b["model"].predict(b["featurizer"](ds.hourly, ds.static, rows))
    saved = pd.read_parquet(trained / "vaso_4h" / "lr" / "predictions_val.parquet")["p"]
    assert np.allclose(p, saved)
    flags = [b["featurizer"].names[i] for i in b["model"].flag_cols]
    assert "map__loc" in flags


def test_robustness_runs_on_chronos_models(data, trained, tmp_path, capsys):
    robustness.main(["--data", str(data), "--results", str(trained), "--bootstrap", "10",
                     "--hist-variable", "map", "--out", str(tmp_path)])
    printed = capsys.readouterr().out
    assert "PROBLEM" not in printed and "CHECK" not in printed
    assert printed.count("-> OK") == 3
    res = pd.read_csv(tmp_path / "robustness_val.csv")
    assert set(res.model) == {"lr", "lightgbm", "ebm"}
    hit = res[(res.experiment == "random_missing") & (res.level > 0) & (res.rows == "all")]
    assert (hit.auroc_delta != 0).any()
