"""Train and evaluate the summary-feature models.

    python -m src.models.train --data data/processed/full --out data/results/full
        [--models lr lightgbm ebm] [--tasks vaso_4h ...] [--test]

Scores are on the VALIDATION patients. --test also scores the test patients: keep it for
final results, so that choices are never made on the test set.
Validation also serves for early stopping / hyperparameters, so its scores are slightly optimistic.

--out (git-ignored, never share models or predictions): metrics.csv, reliability.csv and, per
task and model, the fitted bundle (.joblib) and row-level predictions (.parquet).
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml

from src.config import REPO_ROOT, DataConfig
from src.evaluation.metrics import evaluate, reliability
from src.features.summary import StaticEncoder, build_features, feature_names
from src.models.summary_models import MODELS, make_model

DEFAULT_MODEL_CONFIG = REPO_ROOT / "configs" / "models.yaml"


class Dataset:
    """Tables written by src.data.build_dataset, with the settings they were built with."""

    def __init__(self, path: Path):
        path = Path(path)
        self.cfg = DataConfig(yaml.safe_load((path / "data_config.yaml").read_text()))
        self.cfg.check()
        self.hourly = pd.read_parquet(path / "hourly.parquet")
        self.labels = pd.read_parquet(path / "labels.parquet")
        self.static = pd.read_parquet(path / "static.parquet")
        self.split = pd.read_parquet(path / "split.parquet")
        if (self.split.groupby("subject_id")["split"].nunique() > 1).any():
            raise ValueError("a patient is in more than one split")
        self.variables = [v for v in self.cfg.dynamic_variables if v in self.hourly]

    def rows(self, task: str, part: str, weighting: str = "none") -> pd.DataFrame:
        """Prediction times at risk for `task` in one split: stay_id, subject_id, pred_hour, y, w.

        w = row weight (mean 1). weighting="stay": 1 / at-risk hours of the stay, so every
        stay has the same total weight; "none": 1."""
        sp = self.split[self.split["split"] == part]
        d = self.labels[["stay_id", "pred_hour", task]].dropna().merge(
            sp[["stay_id", "subject_id"]], on="stay_id", how="inner")
        d = d.rename(columns={task: "y"}).reset_index(drop=True)
        d["w"] = row_weights(d["stay_id"], weighting)
        return d


def row_weights(stay_id: pd.Series, weighting: str) -> np.ndarray:
    if weighting in (None, "none"):
        return np.ones(len(stay_id))
    if weighting != "stay":
        raise ValueError(f"weighting must be 'stay' or 'none', not {weighting!r}")
    w = 1.0 / stay_id.map(stay_id.value_counts()).to_numpy(dtype=float)
    return w / w.mean() if len(w) else w


def cap_rows(d: pd.DataFrame, n, seed: int) -> pd.DataFrame:
    """Uniform random subset, so the event rate stays the same on average (weights are kept:
    they were computed on all rows, so long stays keep their share)."""
    if n is None or len(d) <= n:
        return d
    keep = np.sort(np.random.default_rng(seed).choice(len(d), int(n), replace=False))
    return d.iloc[keep].reset_index(drop=True)


class Featurizer:
    """Rows -> matrix. Fitted on training stays; `hourly` can be a corrupted table."""

    def __init__(self, ds: Dataset, settings: dict, chunk_stays: int):
        self.settings, self.chunk_stays, self.variables = settings, chunk_stays, ds.variables
        train = ds.split.loc[ds.split["split"] == "train", "stay_id"]
        self.encoder = StaticEncoder().fit(ds.static[ds.static["stay_id"].isin(train)])
        self.names = feature_names(self.variables, settings) + self.encoder.names

    def __call__(self, hourly: pd.DataFrame, static: pd.DataFrame, rows: pd.DataFrame) -> np.ndarray:
        st = self.encoder.transform(static, rows["stay_id"].to_numpy())
        return build_features(hourly, rows, self.variables, self.settings, st, self.chunk_stays)


def predict_rows(ds: Dataset, feat: Featurizer, rows: pd.DataFrame, models: dict,
                 max_rows: int = 200_000) -> dict:
    """Probabilities of several models, a slice of rows at a time (memory)."""
    out = {m: np.empty(len(rows)) for m in models}
    for a in range(0, len(rows), max_rows):
        X = feat(ds.hourly, ds.static, rows.iloc[a:a + max_rows])
        for m, model in models.items():
            out[m][a:a + max_rows] = model.predict(X)
    return out


def run(ds: Dataset, mcfg: dict, out: Path, models: list, tasks: list, with_test: bool) -> pd.DataFrame:
    out.mkdir(parents=True, exist_ok=True)
    (out / "models_config.yaml").write_text(yaml.safe_dump(mcfg, sort_keys=False))
    (out / "data_config.yaml").write_text(yaml.safe_dump(ds.cfg.raw, sort_keys=False))
    seed, ev = mcfg["seed"], mcfg["evaluation"]
    weighting = mcfg.get("weighting", "none")
    feat = Featurizer(ds, mcfg["features"], mcfg["training"]["chunk_stays"])
    results, rel = [], []
    for task in tasks:
        tr = cap_rows(ds.rows(task, "train", weighting), mcfg["training"]["max_train_rows"], seed)
        tune = cap_rows(ds.rows(task, "val", weighting), mcfg["training"]["max_tuning_rows"], seed)
        if tr["y"].nunique() < 2 or tune["y"].nunique() < 2:
            print(f"{task}: skipped, train or validation has no events")
            continue
        t0 = time.time()
        X, Xv = feat(ds.hourly, ds.static, tr), feat(ds.hourly, ds.static, tune)
        print(f"{task}: {X.shape[0]} training rows, {X.shape[1]} features "
              f"({time.time() - t0:.0f}s)", flush=True)
        fitted = {}
        for name in models:
            t0 = time.time()
            model = make_model(name, mcfg["models"][name], seed).fit(
                X, tr["y"].to_numpy(), Xv, tune["y"].to_numpy(), tr["subject_id"].to_numpy(), feat.names,
                w=tr["w"].to_numpy(), w_val=tune["w"].to_numpy())
            folder = out / task / name
            folder.mkdir(parents=True, exist_ok=True)
            joblib.dump({"model": model, "featurizer": feat, "task": task}, folder / "bundle.joblib")
            fitted[name] = model
            print(f"  {name:9s} trained in {time.time() - t0:.0f}s {model.info}", flush=True)
        del X, Xv
        for part in ["val", "test"] if with_test else ["val"]:
            d = ds.rows(task, part, weighting)
            t0 = time.time()
            for name, p in predict_rows(ds, feat, d, fitted).items():
                d.assign(p=p).to_parquet(out / task / name / f"predictions_{part}.parquet", index=False)
                r = evaluate(d["y"], p, d["subject_id"], ev["n_bootstrap"], seed,
                             weight=None if weighting in (None, "none") else d["w"])
                results.append({"task": task, "model": name, "split": part, "weighting": weighting,
                                "stays": d["stay_id"].nunique(), **r})
                rel.append(reliability(d["y"], p, ev["reliability_bins"],
                                       weight=None if weighting in (None, "none") else d["w"])
                           .assign(task=task, model=name, split=part))
            print(f"  scored {len(d)} {part} rows in {time.time() - t0:.0f}s", flush=True)
        # saved after every task, so an interruption does not lose finished ones
        pd.DataFrame(results).to_csv(out / "metrics.csv", index=False)
        pd.concat(rel).to_csv(out / "reliability.csv", index=False)
    res = pd.DataFrame(results)
    return res


def print_results(res: pd.DataFrame) -> None:
    if len(res):
        cols = ["task", "model", "split", "event_rate", "auroc", "auroc_lo", "auroc_hi", "auprc", "brier"]
        print(res[cols].round(3).to_string(index=False))


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--data", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--config", type=Path, default=DEFAULT_MODEL_CONFIG)
    a.add_argument("--models", nargs="+", choices=list(MODELS), default=list(MODELS))
    a.add_argument("--tasks", nargs="+", default=None)
    a.add_argument("--test", action="store_true", help="also score the test patients (final results only)")
    a = a.parse_args()
    ds = Dataset(a.data)
    tasks = a.tasks or ds.cfg.label_columns
    unknown = set(tasks) - set(ds.cfg.label_columns)
    if unknown:
        raise SystemExit(f"unknown tasks {sorted(unknown)}; known: {ds.cfg.label_columns}")
    res = run(ds, yaml.safe_load(a.config.read_text()), a.out, a.models, tasks, a.test)
    print_results(res)
    print("->", a.out)


if __name__ == "__main__":
    main()
