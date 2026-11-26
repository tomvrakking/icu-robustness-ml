"""Baseline features look only at the past; the script runs end to end. Synthetic data only."""
import sys

import numpy as np
import pandas as pd
import yaml

from src.config import load_data_config
from src.models import baseline


def _hourly(n_stays=3, hours=30, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(n_stays):
        for h in range(-2, hours):
            rows.append({"stay_id": s, "hour": h,
                         "heart_rate": rng.normal(80, 10) if rng.random() < 0.7 else np.nan,
                         "lactate": rng.normal(2, 1) if rng.random() < 0.1 else np.nan})
    return pd.DataFrame(rows)


def test_features_use_only_hours_before_T():
    hourly = _hourly()
    T = 12
    f1 = baseline.window_features(hourly, ["heart_rate", "lactate"], 6)
    changed = hourly.copy()
    changed.loc[changed.hour >= T, ["heart_rate", "lactate"]] = 999.0
    f2 = baseline.window_features(changed, ["heart_rate", "lactate"], 6)
    a, b = f1[f1.pred_hour <= T], f2[f2.pred_hour <= T]
    pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True))


def test_window_limits_and_hours_since():
    hourly = pd.DataFrame({"stay_id": 0, "hour": range(10),
                           "x": [5.0, np.nan, np.nan, 7.0] + [np.nan] * 6})
    f = baseline.window_features(hourly, ["x"], 3).set_index("pred_hour")
    assert f.loc[1, "x_last"] == 5 and f.loc[1, "x_hours_since"] == 1
    assert f.loc[3, "x_last"] == 5 and f.loc[3, "x_hours_since"] == 3
    assert f.loc[4, "x_last"] == 7 and f.loc[4, "x_min"] == 7       # 5.0 left the 3 h window
    assert np.isnan(f.loc[7, "x_last"]) and f.loc[7, "x_hours_since"] == 4  # nothing in window


def test_runs_end_to_end(tmp_path, monkeypatch):
    rng = np.random.default_rng(1)
    n = 300
    hourly = _hourly(n_stays=n, hours=20, seed=1)
    risk = hourly.groupby("stay_id")["heart_rate"].mean() > 80
    labels = []
    for s in range(n):
        for T in range(4, 20):
            p = 0.3 if risk[s] else 0.03
            labels.append({"stay_id": s, "pred_hour": T, "vaso_4h": float(rng.random() < p),
                           "vaso_12h": float(rng.random() < p), "mortality_24h": float(rng.random() < p)})
    d = tmp_path / "proc"
    d.mkdir()
    hourly.to_parquet(d / "hourly.parquet")
    pd.DataFrame(labels).to_parquet(d / "labels.parquet")
    pd.DataFrame({"stay_id": range(n), "age": 60, "sex_male": 1.0, "admission_type": "EW",
                  "admission_location": "ER", "first_careunit": "MICU", "height": None,
                  "admission_weight": 80.0}).to_parquet(d / "static.parquet")
    sp = np.where(np.arange(n) < 200, "train", np.where(np.arange(n) < 250, "val", "test"))
    pd.DataFrame({"stay_id": range(n), "subject_id": range(n), "split": sp}).to_parquet(d / "split.parquet")
    (d / "data_config.yaml").write_text(yaml.safe_dump(load_data_config().raw))
    monkeypatch.setattr(sys, "argv", ["baseline", "--data", str(d), "--bootstrap", "20",
                                      "--out", str(tmp_path / "res")])
    baseline.main()
    res = pd.read_csv(tmp_path / "res/baseline_proc_w24.csv")
    assert len(res) == 6 and res["auroc"].between(0, 1).all()
