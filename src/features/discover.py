"""Exploratory search for chart and lab items that are not inputs yet.

    python -m src.features.discover --mimic-dir data/raw/mimiciv/3.1 --data data/processed/full \
        --out data/results/discovery

Every numeric chart / lab item measured in at least --min-coverage of the sampled stays becomes a
candidate with three features: last value, hours since it, number of values in the last 24 h.
Chart items in --skip-categories are left out (copies of lab results, alarms, care activities).
LightGBM is trained on the current features plus all candidates, then each candidate is ranked by
how much validation AUROC / AUPRC drop when its columns are shuffled, with patient-level
bootstrap CIs. A sample of training patients and all validation patients (half for early
stopping, half for the ranking).

The output is a list to review by hand (outcome proxies, items charted because of the outcome),
not a selection.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pcomp
import pyarrow.csv as pc
import yaml

from src.data.extract import available_time, hour_bin
from src.data.partition import needed_items
from src.evaluation.compare import compare_predictions
from src.features.summary import build_features, feature_names
from src.config import DEFAULT_MODEL_CONFIG, load_model_config
from src.data.dataset import Dataset, cap_rows
from src.features.featurizer import Featurizer
from src.models.registry import make_model
from src.models.train import set_lab_hold

# last value, hours since it, number of values in the last 24 h
CANDIDATE_SETTINGS = {"window_hours": 24, "full_history": True, "window_stats": ["count"],
                      "history_stats": [], "indicators": True}
# chart categories left out: lab results also in labevents, alarm limits, and records of care
# activities that track what staff do rather than the patient's state
SKIP_CATEGORIES = ["Labs", "Alarms", "Treatments", "Access Lines - Invasive", "General"]
SOURCES = {  # source: (file, id column, table name in needed_items)
    "chart": ("icu/chartevents.csv.gz", "stay_id", "icu/chartevents"),
    "lab": ("hosp/labevents.csv.gz", "subject_id", "hosp/labevents"),
}


def read_numeric(path: Path, id_col: str, ids, skip_items: set) -> pd.DataFrame:
    """Rows with a numeric value for the given ids, except skip_items."""
    cols = {id_col: pa.int64(), "itemid": pa.int64(), "charttime": pa.string(),
            "storetime": pa.string(), "valuenum": pa.float64()}
    ids = pa.array(sorted(ids), pa.int64())
    skip = pa.array(sorted(skip_items), pa.int64())
    parts = []
    with pc.open_csv(path, read_options=pc.ReadOptions(block_size=64 << 20),
                     parse_options=pc.ParseOptions(newlines_in_values=True),
                     convert_options=pc.ConvertOptions(include_columns=list(cols), column_types=cols,
                                                       strings_can_be_null=True)) as reader:
        for rb in reader:
            keep = pcomp.and_(pcomp.is_in(rb.column(id_col), value_set=ids),
                              pcomp.invert(pcomp.is_in(rb.column("itemid"), value_set=skip)))
            t = pa.Table.from_batches([rb]).filter(pcomp.and_(keep, pcomp.is_valid(rb.column("valuenum"))))
            if len(t):
                parts.append(t)
    df = pa.concat_tables(parts).to_pandas() if parts else pd.DataFrame(columns=list(cols))
    for c in ("charttime", "storetime"):
        df[c] = pd.to_datetime(df[c], format="ISO8601")
    return df


def candidate_events(mimic_dir: Path, stays: pd.DataFrame, cfg, source: str,
                     skip_items: set = frozenset()) -> pd.DataFrame:
    """Hourly means (stay_id, hour, itemid, valuenum) of every numeric item that is not an input
    yet. Chart items inside the ICU stay, labs also before it (as in src.data.extract)."""
    file, id_col, table = SOURCES[source]
    skip = (needed_items(cfg)[table] | set(skip_items)
            | {i for o in cfg.outcomes.values() for i in o.get("itemids", [])})
    df = read_numeric(Path(mimic_dir) / file, id_col, stays[id_col].unique(), skip)
    df["avail"] = available_time(df, cfg)
    df = df.drop(columns=["charttime", "storetime"]).merge(
        stays[["stay_id", "subject_id", "intime", "outtime", "pre_icu_hours"]], on=id_col)
    before = df["pre_icu_hours"] if source == "lab" else 0
    start = df["intime"] - pd.to_timedelta(before, unit="h")
    df = df[(df["avail"] >= start) & (df["avail"] < df["outtime"])]
    df = df.assign(hour=hour_bin(df["avail"], df["intime"]).astype(np.int32))
    return df.groupby(["stay_id", "hour", "itemid"], as_index=False)["valuenum"].mean()


def candidate_table(mimic_dir: Path, ds: Dataset, stays: pd.DataFrame, min_coverage: float,
                    skip_categories=(), log=print) -> tuple:
    """Hourly table of the candidates on the dataset grid, and their coverage."""
    grid = ds.hourly.loc[ds.hourly["stay_id"].isin(stays["stay_id"]), ["stay_id", "hour"]]
    grid = grid.sort_values(["stay_id", "hour"]).reset_index(drop=True)
    labels = item_labels(mimic_dir)
    skipped = set(labels.loc[(labels["source"] == "chart") & labels["category"].isin(skip_categories),
                             "itemid"])
    log(f"chart items left out by category: {len(skipped)}")
    cover = []
    for source in SOURCES:
        t0 = time.time()
        ev = candidate_events(mimic_dir, stays, ds.cfg, source, skipped if source == "chart" else ())
        frac = ev.groupby("itemid")["stay_id"].nunique() / len(stays)
        kept = frac.index[frac >= min_coverage]
        log(f"{source}: {len(frac)} numeric items, {len(kept)} in at least {min_coverage:.0%} "
            f"of the stays ({time.time() - t0:.0f}s)")
        wide = (ev[ev["itemid"].isin(kept)].set_index(["stay_id", "hour", "itemid"])["valuenum"]
                .unstack("itemid").astype(np.float32))
        wide.columns = [f"{source}_{i}" for i in wide.columns]
        grid = grid.merge(wide.reset_index(), on=["stay_id", "hour"], how="left")
        cover.append(pd.DataFrame({"variable": [f"{source}_{i}" for i in kept], "source": source,
                                   "itemid": kept, "stays_measured": frac[kept].to_numpy()}))
        del ev, wide
    cover = pd.concat(cover, ignore_index=True)
    icu = grid[grid["hour"] >= 0]
    cover["icu_hours_measured"] = icu[cover["variable"]].notna().mean().to_numpy()
    return grid, cover


def item_labels(mimic_dir: Path) -> pd.DataFrame:
    """Label, category and unit of each chart and lab item."""
    parts = []
    for source, file, cols in (("chart", "icu/d_items.csv.gz", ["itemid", "label", "category", "unitname"]),
                               ("lab", "hosp/d_labitems.csv.gz", ["itemid", "label", "category", "fluid"])):
        path = Path(mimic_dir) / file
        if path.exists():
            d = pd.read_csv(path)
            parts.append(d[[c for c in cols if c in d]].rename(columns={"unitname": "unit"})
                         .assign(source=source))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["itemid", "source"])


def drop_with_ci(rows: pd.DataFrame, p_ref, p_new, n_bootstrap: int, seed: int) -> dict:
    """ref - new for AUROC and AUPRC, with a paired patient-level bootstrap 95 % CI."""
    r = compare_predictions(rows.assign(p=p_new), rows.assign(p=p_ref), n_bootstrap, seed)
    return {f"{m}_{k}": r[f"{m}_diff{s}"] for m in ("auroc", "auprc")
            for k, s in (("drop", ""), ("drop_lo", "_lo"), ("drop_hi", "_hi"))}


def rank_candidates(X, y, Xs, ys, Xv, rows, names, groups, lgb_settings, seed, top,
                    n_bootstrap=500, log=print):
    """Fits LightGBM, then the validation drop when each candidate's columns are shuffled
    (for the `top` candidates by gain). rows: stay_id, pred_hour, subject_id, y of Xv."""
    model = make_model("lightgbm", lgb_settings, seed).fit(X, y, Xs, ys, None, names)
    gain = pd.Series(model.model.booster_.feature_importance("gain"), index=names)
    p = model.predict(Xv)
    out = pd.DataFrame({"variable": list(groups)})
    out["gain_share"] = [gain.iloc[cols].sum() / gain.sum() for cols in groups.values()]
    # share of the gain from the value itself, not from when / how often it is measured
    with np.errstate(invalid="ignore", divide="ignore"):
        out["value_share"] = [gain.iloc[cols[0]] / gain.iloc[cols].sum() for cols in groups.values()]
    rng = np.random.default_rng(seed)
    best = out.sort_values("gain_share", ascending=False).head(top)
    t0 = time.time()
    for i, v in zip(best.index, best["variable"]):
        cols = groups[v]
        saved = Xv[:, cols].copy()
        Xv[:, cols] = saved[rng.permutation(len(Xv))]
        p_new = model.predict(Xv)
        Xv[:, cols] = saved
        for k, v in drop_with_ci(rows, p, p_new, n_bootstrap, seed).items():
            out.loc[i, k] = v
    log(f"  shuffled {len(best)} candidates ({time.time() - t0:.0f}s)")
    return out, p, model.info


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--mimic-dir", type=Path, required=True)
    a.add_argument("--data", type=Path, required=True, help="dataset from build_dataset")
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--config", type=Path, default=DEFAULT_MODEL_CONFIG)
    a.add_argument("--tasks", nargs="+", default=None)
    a.add_argument("--train-patients", type=int, default=12000,
                   help="training patients used (all validation patients are used)")
    a.add_argument("--min-coverage", type=float, default=0.05,
                   help="keep items measured in at least this fraction of the stays")
    a.add_argument("--top", type=int, default=60, help="candidates ranked by shuffling")
    a.add_argument("--max-train-rows", type=int, default=500_000)
    a.add_argument("--max-val-rows", type=int, default=1_000_000)
    a.add_argument("--skip-categories", nargs="*", default=SKIP_CATEGORIES,
                   help="chart item categories (d_items) left out")
    a.add_argument("--lab-hold-hours", type=int, default=None, metavar="HOURS")
    a.add_argument("--profile", default=None, help="configs/profiles/<name>.yaml, e.g. demo")
    a = a.parse_args()

    t0 = time.time()
    mcfg = load_model_config(a.config, a.profile)
    set_lab_hold(mcfg, a.lab_hold_hours)
    seed = mcfg["seed"]
    ds = Dataset(a.data)
    tasks = a.tasks or ds.cfg.label_columns
    rng = np.random.default_rng(seed)

    # sample patients; split the validation patients into early stopping / ranking halves
    train_pats = ds.split.loc[ds.split["split"] == "train", "subject_id"].unique()
    val_pats = ds.split.loc[ds.split["split"] == "val", "subject_id"].unique()
    pats = np.r_[rng.choice(train_pats, min(a.train_patients, len(train_pats)), replace=False), val_pats]
    sp = ds.split[ds.split["subject_id"].isin(pats)].copy()
    stop_pats = set(rng.choice(val_pats, len(val_pats) // 2, replace=False))
    sp.loc[sp["subject_id"].isin(stop_pats), "split"] = "stop"
    stays = pd.read_parquet(a.data / "stays.parquet")
    stays = stays[stays["stay_id"].isin(sp["stay_id"])].reset_index(drop=True)
    print(f"{len(pats)} patients, {len(stays)} stays "
          f"(split: {sp.groupby('split')['subject_id'].nunique().to_dict()})", flush=True)

    cand, cover = candidate_table(a.mimic_dir, ds, stays, a.min_coverage, a.skip_categories,
                                  log=lambda m: print(m, flush=True))
    variables = list(cover["variable"])
    cand_names = feature_names(variables, CANDIDATE_SETTINGS)[2:]  # time features are in base
    per = len(cand_names) // max(len(variables), 1)
    feat = Featurizer(ds, mcfg["features"], mcfg["training"]["chunk_stays"])
    names = feat.names + cand_names
    groups = {v: [len(feat.names) + k * per + j for j in range(per)] for k, v in enumerate(variables)}
    labels = item_labels(a.mimic_dir)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "settings.yaml").write_text(yaml.safe_dump(
        {**{k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()},
         "candidate_features": CANDIDATE_SETTINGS, "lightgbm": mcfg["models"]["lightgbm"]},
        sort_keys=False))

    summary = []
    for task in tasks:
        d = ds.labels[["stay_id", "pred_hour", task]].dropna().rename(columns={task: "y"})
        d = d.merge(sp[["stay_id", "subject_id", "split"]], on="stay_id")
        parts = {}
        for part, cap in (("train", a.max_train_rows), ("stop", a.max_val_rows), ("val", a.max_val_rows)):
            r = cap_rows(d[d["split"] == part].reset_index(drop=True), cap, seed)
            Xc = build_features(cand, r, variables, CANDIDATE_SETTINGS, chunk_stays=2000)[:, 2:]
            parts[part] = (np.hstack([feat(ds.hourly, ds.static, r), Xc]), r["y"].to_numpy(), r)
        if any(len(np.unique(y)) < 2 for _, y, _ in parts.values()):
            print(f"{task}: skipped, a split has no events")
            continue
        (X, y, _), (Xs, ys, _), (Xv, yv, rows) = parts["train"], parts["stop"], parts["val"]
        n_boot = mcfg["evaluation"]["n_bootstrap"]
        print(f"{task}: {len(X)} train rows, {X.shape[1]} features", flush=True)
        n = len(feat.names)
        base = make_model("lightgbm", mcfg["models"]["lightgbm"], seed).fit(
            X[:, :n], y, Xs[:, :n], ys, None, feat.names)
        p_base = base.predict(Xv[:, :n])
        ranked, p_all, info = rank_candidates(X, y, Xs, ys, Xv, rows, names, groups,
                                              mcfg["models"]["lightgbm"], seed, a.top, n_boot,
                                              log=lambda m: print(m, flush=True))
        gain = compare_predictions(rows.assign(p=p_base), rows.assign(p=p_all), n_boot, seed)
        ranked = (cover.merge(labels, on=["source", "itemid"], how="left").merge(ranked, on="variable")
                  .sort_values(["auprc_drop", "gain_share"], ascending=False, na_position="last"))
        ranked.to_csv(a.out / f"candidates_{task}.csv", index=False)
        summary.append({"task": task, "train_rows": len(X), "val_rows": len(Xv),
                        "val_patients": rows["subject_id"].nunique(), "event_rate": float(yv.mean()),
                        "candidates": len(variables), "trees_with_all": info["trees"],
                        **{f"{m}_{k}": gain[f"{m}_{s}"] for m in ("auroc", "auprc")
                           for k, s in (("current", "base"), ("with_all", "other"), ("gain", "diff"),
                                        ("gain_lo", "diff_lo"), ("gain_hi", "diff_hi"))}})
        cols = ["variable", "label", "category", "stays_measured", "value_share",
                "auprc_drop", "auprc_drop_lo", "auprc_drop_hi"]
        print(ranked[[c for c in cols if c in ranked]].head(20).round(4).to_string(index=False), flush=True)
        del X, Xs, Xv, parts
    pd.DataFrame(summary).to_csv(a.out / "summary.csv", index=False)
    print(pd.DataFrame(summary).round(4).to_string(index=False))
    print(f"exploratory, validation only. done in {time.time() - t0:.0f}s -> {a.out}")


if __name__ == "__main__":
    main()
