"""Leakage checks on a built dataset.

    python -m src.evaluation.leakage_checks --data data/processed/full

1. no patient in two splits
2. removing data from hour T on does not change the features at T
3. no outcome column in the inputs
4. shuffled labels give an AUROC around 0.5
5. no single feature with a suspiciously high AUROC
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.evaluation.metrics import point_metrics
from src.models.registry import make_model
from src.config import DEFAULT_MODEL_CONFIG, load_model_config
from src.data.dataset import Dataset, cap_rows
from src.features.featurizer import Featurizer


def future_blanked(ds: Dataset, feat: Featurizer, n_stays: int = 200, seed: int = 0) -> int:
    """Number of features that change when bins >= T are removed (should be 0)."""
    rng = np.random.default_rng(seed)
    one = ds.labels.sample(frac=1, random_state=seed).drop_duplicates("stay_id")
    one = one.iloc[rng.permutation(len(one))[:n_stays]].reset_index(drop=True)
    h = ds.hourly[ds.hourly["stay_id"].isin(one["stay_id"])].copy()
    before = feat(h, ds.static, one)
    T = h["stay_id"].map(one.set_index("stay_id")["pred_hour"])
    h.loc[h["hour"] >= T, ds.variables] = np.nan
    after = feat(h, ds.static, one)
    same = np.isclose(before, after, rtol=1e-4, atol=1e-4, equal_nan=True)
    return int((~same).any(axis=0).sum())


def single_feature_auroc(X, y, patients, names, top: int = 10, min_patients: int = 10) -> pd.Series:
    """Best single features, only among those measured in enough patients."""
    s, patients = {}, np.asarray(patients)
    for i, n in enumerate(names):
        col = X[:, i]
        ok = ~np.isnan(col)
        if all(len(np.unique(patients[ok & (y == k)])) >= min_patients for k in (0, 1)):
            a = point_metrics(y[ok], col[ok])["auroc"]
            s[n] = max(a, 1 - a)
    return pd.Series(s).sort_values(ascending=False).head(top)


def shuffled_label_auroc(ds, feat, task, mcfg, seeds: int = 30, max_rows: int = 30_000) -> list:
    tr, va = cap_rows(ds.rows(task, "train"), max_rows, 0), cap_rows(ds.rows(task, "val"), max_rows, 1)
    if tr["y"].nunique() < 2 or va["y"].nunique() < 2:
        return []
    X, Xv = feat(ds.hourly, ds.static, tr), feat(ds.hourly, ds.static, va)
    out = []
    settings = {**mcfg["models"]["lr"], "C": [0.001]}
    for s in range(seeds):
        y = np.random.default_rng(s).permutation(tr["y"].to_numpy())
        m = make_model("lr", settings, s).fit(X, y, Xv, va["y"].to_numpy(),
                                              tr["subject_id"].to_numpy(), feat.names)
        out.append(point_metrics(va["y"], m.predict(Xv))["auroc"])
    return out


def run_checks(data: Path, mcfg: dict) -> None:
    ds = Dataset(data)
    feat = Featurizer(ds, mcfg["features"], mcfg["training"]["chunk_stays"])
    print("1. patients in more than one split: 0 (checked on loading)")
    print("2. features changed by erasing the future:", future_blanked(ds, feat))
    bad = [n for n in feat.names if n.split("__")[0] in set(ds.cfg.label_columns) | set(ds.cfg.outcomes)]
    print("3. outcome columns among the inputs:", bad or 0)
    for task in ds.cfg.label_columns:
        au = shuffled_label_auroc(ds, feat, task, mcfg)
        va = ds.rows(task, "val")
        n = va.loc[va["y"] == 1, "subject_id"].nunique()
        print(f"4. {task}: shuffled labels, {len(au)} repeats: " + (
            f"mean AUROC {np.mean(au):.2f} (sd {np.std(au):.2f}, se {np.std(au) / len(au) ** .5:.2f}); "
            f"{n} validation patients with an event" if au else "skipped (no events)"))
        tr = cap_rows(ds.rows(task, "train"), 100_000, 0)
        if tr["y"].nunique() == 2:
            top = single_feature_auroc(feat(ds.hourly, ds.static, tr), tr["y"].to_numpy(),
                                       tr["subject_id"], feat.names)
            print(f"5. {task}: strongest single features (training patients):")
            print(top.round(3).to_string())


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--data", type=Path, required=True)
    a.add_argument("--config", type=Path, default=DEFAULT_MODEL_CONFIG)
    a.add_argument("--profile", default=None, help="configs/profiles/<name>.yaml, e.g. demo")
    a = a.parse_args()
    run_checks(a.data, load_model_config(a.config, a.profile))


if __name__ == "__main__":
    main()
