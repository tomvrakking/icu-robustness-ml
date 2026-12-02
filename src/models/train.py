"""Train and evaluate the models on the summary features.

    python -m src.models.train --data data/processed/full --out data/results/full [--test]

Scores are on validation unless --test is given (only use it for the final results).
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
from src.features.hold import hold_values, lab_hold
from src.features.summary import StaticEncoder, build_features, feature_names
from src.models.summary_models import MODELS, make_model

DEFAULT_MODEL_CONFIG = REPO_ROOT / "configs" / "models.yaml"


class Dataset:
    """Tables written by build_dataset."""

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
        """At-risk prediction times of one split, with label y and weight w."""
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
    """Random subset of at most n rows."""
    if n is None or len(d) <= n:
        return d
    keep = np.sort(np.random.default_rng(seed).choice(len(d), int(n), replace=False))
    return d.iloc[keep].reset_index(drop=True)


class Featurizer:
    """Builds the feature matrix (hourly can be a corrupted table)."""

    def __init__(self, ds: Dataset, settings: dict, chunk_stays: int):
        self.settings, self.chunk_stays, self.variables = settings, chunk_stays, ds.variables
        self.labs = [v for v in ds.cfg.labs if v in ds.variables]
        train = ds.split.loc[ds.split["split"] == "train", "stay_id"]
        self.encoder = StaticEncoder().fit(ds.static[ds.static["stay_id"].isin(train)])
        self.names = feature_names(self.variables, settings) + self.encoder.names

    def __call__(self, hourly: pd.DataFrame, static: pd.DataFrame, rows: pd.DataFrame) -> np.ndarray:
        st = self.encoder.transform(static, rows["stay_id"].to_numpy())
        hold = self.settings.get("lab_hold_hours")
        return build_features(hourly, rows, self.variables, self.settings, st, self.chunk_stays,
                              hold_hours={v: hold for v in self.labs} if hold else None)

    def grid(self, hourly: pd.DataFrame) -> pd.DataFrame:
        """Hourly grid with labs visible for lab_hold_hours (input of sequence models)."""
        return hold_values(hourly, lab_hold(self.variables, self.labs,
                                            self.settings.get("lab_hold_hours")))


def masked_hourly(ds: Dataset, stay_ids, setting: dict, seed: int) -> pd.DataFrame:
    """Hourly table of `stay_ids` where a share `frac_stays` of the stays loses part of its
    measured values (random_missing, one fraction from `fracs` per stay)."""
    from src.corruption.corruptions import random_missing
    stays = np.unique(np.asarray(stay_ids))
    rng = np.random.default_rng(seed)
    hit = stays[rng.random(len(stays)) < setting["frac_stays"]]
    level = dict(zip(hit, rng.choice(setting["fracs"], len(hit))))
    h = ds.hourly[ds.hourly["stay_id"].isin(stays)]
    parts = [h[~h["stay_id"].isin(hit)]]
    for i, frac in enumerate(setting["fracs"]):
        ids = [s for s, f in level.items() if f == frac]
        if ids:
            part = h[h["stay_id"].isin(ids)]
            parts.append(random_missing(part, frac, seed=seed + i, cfg=ds.cfg).data[h.columns])
    return pd.concat(parts, ignore_index=True).sort_values(["stay_id", "hour"], ignore_index=True)


def predict_rows(ds: Dataset, feat: Featurizer, rows: pd.DataFrame, models: dict,
                 max_rows: int = 200_000) -> dict:
    """Predictions of each model, computed in slices to save memory."""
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
        fitted, masked = {}, {}
        for name in models:
            t0 = time.time()
            mask = mcfg["models"][name].get("mask_missing")
            Xt = X
            if mask:  # train on stays that lost part of their values, tune on clean ones
                key = repr(sorted(mask.items()))
                if key not in masked:
                    masked[key] = feat(masked_hourly(ds, tr["stay_id"], mask, seed), ds.static, tr)
                Xt = masked[key]
            model = make_model(name, mcfg["models"][name], seed).fit(
                Xt, tr["y"].to_numpy(), Xv, tune["y"].to_numpy(), tr["subject_id"].to_numpy(), feat.names,
                w=tr["w"].to_numpy(), w_val=tune["w"].to_numpy())
            folder = out / task / name
            folder.mkdir(parents=True, exist_ok=True)
            joblib.dump({"model": model, "featurizer": feat, "task": task}, folder / "bundle.joblib")
            fitted[name] = model
            print(f"  {name:9s} trained in {time.time() - t0:.0f}s {model.info}", flush=True)
        del X, Xv, masked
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
        # save after each task in case the run is interrupted
        pd.DataFrame(results).to_csv(out / "metrics.csv", index=False)
        pd.concat(rel).to_csv(out / "reliability.csv", index=False)
    res = pd.DataFrame(results)
    return res


def print_results(res: pd.DataFrame) -> None:
    if len(res):
        cols = ["task", "model", "split", "event_rate", "auroc", "auroc_lo", "auroc_hi", "auprc", "brier"]
        print(res[cols].round(3).to_string(index=False))


def set_lab_hold(mcfg: dict, hours) -> None:
    if hours is not None:
        mcfg["features"]["lab_hold_hours"] = hours


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--data", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--config", type=Path, default=DEFAULT_MODEL_CONFIG)
    a.add_argument("--models", nargs="+", choices=list(MODELS), default=list(MODELS))
    a.add_argument("--tasks", nargs="+", default=None)
    a.add_argument("--test", action="store_true", help="also score the test set")
    a.add_argument("--lab-hold-hours", type=int, default=None, metavar="HOURS",
                   help="hours a lab value stays usable as the last value (0 = no limit; "
                        "default from the models config)")
    a = a.parse_args()
    ds = Dataset(a.data)
    tasks = a.tasks or ds.cfg.label_columns
    unknown = set(tasks) - set(ds.cfg.label_columns)
    if unknown:
        raise SystemExit(f"unknown tasks {sorted(unknown)}; known: {ds.cfg.label_columns}")
    mcfg = yaml.safe_load(a.config.read_text())
    set_lab_hold(mcfg, a.lab_hold_hours)
    res = run(ds, mcfg, a.out, a.models, tasks, a.test)
    print_results(res)
    print("->", a.out)


if __name__ == "__main__":
    main()
