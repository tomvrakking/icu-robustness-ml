"""Invented data and settings shared by the tests (never MIMIC rows). Fixtures: conftest.py."""
import copy

import numpy as np
import pandas as pd
import yaml

from src.config import load_data_config, load_model_config

MCFG = load_model_config()
S = {**MCFG["features"], "history_stats": ["mean", "min", "max", "count"]}


def toy(n_stays=5, seed=0):
    rng = np.random.default_rng(seed)
    parts = []
    for s in range(n_stays):
        h = np.arange(-int(rng.integers(0, 30)), int(rng.integers(8, 70)))
        x = rng.normal(80, 10, len(h))
        x[rng.random(len(h)) < 0.6] = np.nan
        parts.append(pd.DataFrame({"stay_id": s * 10 + 1, "hour": h, "hr": x, "never": np.nan}))
    return pd.concat(parts, ignore_index=True)


def keys_of(hourly, first=4):
    last = hourly.groupby("stay_id").hour.max()
    return pd.DataFrame([(s, t) for s, l in last.items() for t in range(first, l + 1)],
                        columns=["stay_id", "pred_hour"])


def write_dataset(path, n=120, seed=0):
    """Invented stays where a falling blood pressure raises the risk."""
    rng = np.random.default_rng(seed)
    cfg = load_data_config()
    path.mkdir()
    H, L, ST, SP = [], [], [], []
    for s in range(n):
        los = int(rng.integers(15, 50))
        sick = rng.random() < 0.5
        hours = np.arange(-3, los)
        bp = 85 - (np.clip(hours, 0, None) if sick else 0) + rng.normal(0, 4, len(hours))
        d = pd.DataFrame(np.nan, index=range(len(hours)), columns=cfg.dynamic_variables)
        d.insert(0, "hour", hours)
        d.insert(0, "stay_id", s)
        d["map"] = np.where(rng.random(len(hours)) < 0.7, bp, np.nan)
        H.append(d)
        t = np.arange(4, los)
        y = (sick & (t > 15) & (rng.random(len(t)) < 0.6)).astype(float)
        L.append(pd.DataFrame({"stay_id": s, "pred_hour": t, **{c: y for c in cfg.label_columns}}))
        ST.append({"stay_id": s, **{c: 1.0 for c in cfg.static_variables},
                   "admission_type": "X", "admission_location": "Y", "first_careunit": "MICU"})
        SP.append({"stay_id": s, "subject_id": s // 2,
                   "split": ["train", "train", "train", "val", "test"][s // 2 % 5]})
    for name, df in {"hourly": pd.concat(H), "labels": pd.concat(L), "static": pd.DataFrame(ST),
                     "split": pd.DataFrame(SP)}.items():
        df.to_parquet(path / f"{name}.parquet", index=False)
    (path / "data_config.yaml").write_text(yaml.safe_dump(cfg.raw))
    return path


def small():
    m = copy.deepcopy(MCFG)
    m["models"]["lightgbm"].update(n_estimators=50)
    m["models"]["ebm"].update(max_rounds=50, outer_bags=2, n_jobs=1)
    m["evaluation"]["n_bootstrap"] = 20
    return m


CFG = load_data_config()


def synthetic_hourly(n_stays=20, n_hours=48, seed=0):
    rng = np.random.default_rng(seed)
    pre = 24
    rows = [(s, hr) for s in range(n_stays) for hr in range(-pre, n_hours)]
    df = pd.DataFrame(rows, columns=["stay_id", "hour"])
    for v in CFG.dynamic_variables:
        x = rng.normal(50, 10, len(df))
        x[rng.random(len(df)) < (0.9 if v in CFG.labs else 0.1)] = np.nan
        df[v] = x.astype(np.float32)
    df.loc[df.hour < 0, CFG.vitals] = np.nan
    # flags built from readings: realistic 0/1 values
    df["arterial_line"] = np.where(df.hour >= 0, df["sbp"].notna().astype(np.float32), np.nan)
    df["gcs_verbal_unscorable"] = np.where(df["gcs"].notna(), (rng.random(len(df)) < 0.3) * 1.0, np.nan)
    df["code_status"] = np.nan
    df["inotropes"] = np.where(df.hour >= 0, 0.0, np.nan)
    return df


def sorted_(df):
    return df.sort_values(["stay_id", "hour"]).reset_index(drop=True)
