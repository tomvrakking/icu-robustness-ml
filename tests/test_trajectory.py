"""Trend, threshold and index features, and the --max-train-rows / --trajectory switches."""
import sys

import numpy as np
import pandas as pd
import pytest

from src.features.summary import TRAJECTORY, build_features, feature_names, trajectory_names
from tests.test_models import MCFG, data, keys_of, small  # noqa: F401  (data is a fixture)

VARS = ["heart_rate", "sbp", "map", "spo2", "urine_output"]
S = {**MCFG["features"], "trajectory": "default"}


def toy(n_stays=6, seed=0):
    rng = np.random.default_rng(seed)
    parts = []
    for s in range(n_stays):
        h = np.arange(-int(rng.integers(0, 10)), int(rng.integers(8, 40)))
        d = pd.DataFrame({"stay_id": s * 10 + 1, "hour": h,
                          "heart_rate": rng.normal(95, 15, len(h)), "sbp": rng.normal(100, 20, len(h)),
                          "map": rng.normal(68, 8, len(h)), "spo2": rng.normal(94, 3, len(h)),
                          "urine_output": rng.gamma(2, 30, len(h))})
        for v in VARS:
            d.loc[rng.random(len(h)) < 0.4, v] = np.nan
        parts.append(d)
    return pd.concat(parts, ignore_index=True)


def reference(past: pd.DataFrame, T: int, first: int) -> dict:
    """Slow version, from the rows of one stay before T."""
    def mean(v, lo, hi):  # hours lo..hi
        x = past.loc[(past.hour >= lo) & (past.hour <= hi), v].dropna()
        return x.mean() if len(x) else np.nan

    out = {}
    for v in TRAJECTORY["trend_variables"]:
        if v not in VARS:
            continue
        for k in TRAJECTORY["trend_hours"]:
            before = np.nan if T - k - 1 < first else mean(v, T - 2 * k, T - k - 1)
            out[f"{v}__trend{k}h"] = mean(v, T - k, T - 1) - before
        out[f"{v}__vsbase"] = mean(v, T - 2, T - 1) - mean(v, -10 ** 6, T - 1)
    h = TRAJECTORY["threshold_hours"]
    for side, op in (("below", np.less), ("above", np.greater)):
        for v, thr in TRAJECTORY[side].items():
            if v in VARS:
                x = past.loc[past.hour >= T - h, v].dropna()
                out[f"{v}__{side}{thr:g}_{h}h"] = op(x, thr).mean() if len(x) else np.nan
    sbp = mean("sbp", T - 2, T - 1)
    out["shock_index_2h"] = mean("heart_rate", T - 2, T - 1) / sbp if sbp > 0 else np.nan
    x = past.loc[past.hour >= T - TRAJECTORY["sum_hours"], "urine_output"].dropna()
    out[f"urine_output__sum{TRAJECTORY['sum_hours']}h"] = x.sum() if len(x) else np.nan
    return out


def test_trajectory_features_match_a_slow_reference():
    h = toy()
    keys = keys_of(h).sample(frac=1, random_state=1).reset_index(drop=True)
    X = pd.DataFrame(build_features(h, keys, VARS, S, chunk_stays=2), columns=feature_names(VARS, S))
    new = trajectory_names(VARS, S)
    assert len(new) == 18 and set(new) <= set(X.columns)  # 4 trends x 3, 3 below, 1 above, index, sum
    for i, k in keys.iterrows():
        stay = h[h.stay_id == k.stay_id]
        want = reference(stay[stay.hour < k.pred_hour], k.pred_hour, stay.hour.min())
        assert set(want) == set(new)
        for name, val in want.items():
            assert X.loc[i, name] == pytest.approx(val, rel=1e-4, abs=1e-4, nan_ok=True), name


def test_trajectory_uses_only_the_past():
    h = toy()
    keys = keys_of(h)
    X = build_features(h, keys, VARS, S)
    later = h.copy()
    T = keys.groupby("stay_id").pred_hour.min().rename("T")
    after = later.join(T, on="stay_id").eval("hour >= T").to_numpy()
    later.loc[after, VARS] = 1000.0
    first = keys.groupby("stay_id").cumcount() == 0
    assert np.array_equal(build_features(later, keys, VARS, S)[first.to_numpy()], X[first.to_numpy()],
                          equal_nan=True)


def test_trajectory_is_off_by_default_and_checked():
    assert MCFG["features"]["trajectory"] is None and trajectory_names(VARS, MCFG["features"]) == []
    assert trajectory_names(VARS, {**S, "trajectory": {"sums": []}})[-1] == "shock_index_2h"
    with pytest.raises(ValueError):
        trajectory_names(VARS, {**S, "trajectory": {"unknown": 1}})
    with pytest.raises(ValueError):
        build_features(toy(1), keys_of(toy(1)), VARS, {**S, "trajectory": {"trend_hours": [0]}})


def test_switches_train_with_all_rows_and_trajectory(data, tmp_path, monkeypatch):  # noqa: F811
    import joblib
    import yaml

    from src.evaluation import robustness
    from src.models import train
    cfg = tmp_path / "small.yaml"
    m = small()
    m["training"]["max_train_rows"] = 100   # the switch must lift this cap
    cfg.write_text(yaml.safe_dump(m))
    monkeypatch.setattr(sys, "argv", ["train", "--data", str(data), "--out", str(tmp_path / "r"),
                                      "--config", str(cfg), "--models", "lr", "lightgbm",
                                      "--tasks", "vaso_4h", "--max-train-rows", "all", "--trajectory"])
    train.main()
    info = pd.read_csv(tmp_path / "r" / "training_info.csv")
    rows = train.Dataset(data).rows("vaso_4h", "train")
    assert (info["fit_rows"] > 100).all() and (info["fit_rows"] < len(rows)).all()
    b = joblib.load(tmp_path / "r" / "vaso_4h" / "lightgbm" / "bundle.joblib")
    assert "map__trend2h" in b["featurizer"].names and "shock_index_2h" in b["featurizer"].names
    res = pd.read_csv(tmp_path / "r" / "metrics.csv")
    assert (res["auroc"] > 0.8).all()
    robustness.main(["--data", str(data), "--results", str(tmp_path / "r"), "--bootstrap", "10",
                     "--experiments", "random_missing", "spike_frac"])
