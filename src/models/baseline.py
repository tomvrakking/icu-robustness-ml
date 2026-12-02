"""Baseline LR and LightGBM on the last `window` hours (last value, hours since, min, max).

    python -m src.models.baseline --data data/processed/subset [--window 24]

Trained on train, early stopping on val, scored on test. outcome_related inputs are
dropped unless --with-outcome-related.
"""
from __future__ import annotations

import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import load_data_config
from src.models.summary_models import n_cpus

CATEGORICAL = ["admission_type", "admission_location", "first_careunit"]


def window_features(hourly: pd.DataFrame, variables: list, window: int) -> pd.DataFrame:
    """Features for T = hour + 1 from the last `window` bins. `hourly` needs every hour."""
    h = hourly.sort_values(["stay_id", "hour"]).reset_index(drop=True)
    vals = h[variables].astype("float32")
    out = {"stay_id": h["stay_id"].to_numpy(), "pred_hour": (h["hour"] + 1).to_numpy()}

    last = vals.groupby(h["stay_id"], sort=False).ffill(limit=window - 1)
    seen_hour = vals.notna().mul(h["hour"].to_numpy(), axis=0).where(vals.notna())
    seen_hour = seen_hour.groupby(h["stay_id"], sort=False).ffill(limit=window - 1)
    since = (h["hour"].to_numpy()[:, None] - seen_hour.to_numpy() + 1)
    since = np.where(np.isnan(since), window + 1, since).astype("float32")
    roll = vals.groupby(h["stay_id"], sort=False).rolling(window, min_periods=1)
    vmin = roll.min().reset_index(level=0, drop=True).sort_index()
    vmax = roll.max().reset_index(level=0, drop=True).sort_index()
    for i, v in enumerate(variables):
        out[f"{v}_last"] = last[v].to_numpy()
        out[f"{v}_hours_since"] = since[:, i]
        out[f"{v}_min"] = vmin[v].to_numpy(dtype="float32")
        out[f"{v}_max"] = vmax[v].to_numpy(dtype="float32")
    return pd.DataFrame(out)


def static_features(static: pd.DataFrame) -> pd.DataFrame:
    s = static.copy()
    for c in ["age", "sex_male", "height", "admission_weight"]:
        if c in s:
            s[c] = pd.to_numeric(s[c], errors="coerce").astype("float32")
    cats = [c for c in CATEGORICAL if c in s]
    return pd.get_dummies(s, columns=cats, dtype="float32")


def bootstrap_metrics(y, p, groups, n_boot: int, seed: int = 0) -> dict:
    """AUROC, AUPRC and Brier with a 95 % patient-level bootstrap CI."""
    fns = {"auroc": roc_auc_score, "auprc": average_precision_score, "brier": brier_score_loss}
    res = {k: f(y, p) for k, f in fns.items()}
    codes, uniq = pd.factorize(groups)
    rng = np.random.default_rng(seed)
    boots = {k: [] for k in fns}
    for _ in range(n_boot):
        w = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))[codes]
        if y[w > 0].min() == y[w > 0].max():
            continue
        for k, f in fns.items():
            boots[k].append(f(y, p, sample_weight=w))
    for k, b in boots.items():
        lo, hi = (np.percentile(b, [2.5, 97.5]) if b else (np.nan, np.nan))
        res[f"{k}_lo"], res[f"{k}_hi"] = lo, hi
    return res


def make_models(seed: int):
    import lightgbm as lgb
    return {
        "logreg": lambda: make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(),
                                        LogisticRegression(C=0.1, max_iter=2000)),
        "lightgbm": lambda: lgb.LGBMClassifier(
            n_estimators=2000, learning_rate=0.03, num_leaves=31, min_child_samples=200,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_lambda=1.0,
            random_state=seed, verbose=-1, n_jobs=n_cpus()),
    }


def fit(name, model, Xtr, ytr, Xva, yva):
    if name == "lightgbm":
        import lightgbm as lgb
        model.fit(Xtr, ytr, eval_set=[(Xva, yva)], eval_metric="average_precision",
                  callbacks=[lgb.early_stopping(100, verbose=False)])
    else:
        model.fit(Xtr, ytr)
    return model


def main() -> None:
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", module="lightgbm")
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True, help="output folder of build_dataset")
    p.add_argument("--window", type=int, default=24)
    p.add_argument("--bootstrap", type=int, default=200)
    p.add_argument("--with-outcome-related", action="store_true")
    p.add_argument("--models", nargs="+", default=["logreg", "lightgbm"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("data/results"))
    a = p.parse_args()
    t0 = time.time()

    cfg = load_data_config(a.data / "data_config.yaml")
    hourly = pd.read_parquet(a.data / "hourly.parquet")
    labels = pd.read_parquet(a.data / "labels.parquet")
    static = pd.read_parquet(a.data / "static.parquet")
    split = pd.read_parquet(a.data / "split.parquet")

    drop = set()
    if not a.with_outcome_related:
        drop = set((cfg.optional_groups.get("outcome_related") or {}).get("variables", {}))
    variables = [c for c in hourly.columns if c not in ("stay_id", "hour") and c not in drop]
    print(f"inputs: {len(variables)} time-varying (dropped: {sorted(drop) or 'none'}), "
          f"window {a.window} h")

    label_cols = list(cfg.label_columns)
    feats = window_features(hourly, variables, a.window)
    del hourly
    keys = labels[["stay_id", "pred_hour"]]
    feats = keys.merge(feats, on=["stay_id", "pred_hour"], how="left")
    stat = keys[["stay_id"]].merge(static_features(static), on="stay_id", how="left")
    meta = keys[["stay_id"]].merge(split[["stay_id", "subject_id", "split"]], on="stay_id",
                                   how="left")
    X_cols = [c for c in feats.columns if c != "stay_id"] + [c for c in stat.columns
                                                              if c != "stay_id"]
    X = np.hstack([feats.drop(columns="stay_id").to_numpy(dtype="float32"),
                   stat.drop(columns="stay_id").to_numpy(dtype="float32")])
    del feats, stat
    which, subj = meta["split"].to_numpy(), meta["subject_id"].to_numpy()
    print(f"features: {len(X_cols)}  rows: {len(X)}  ({time.time() - t0:.0f}s)")

    rows, importances = [], []
    models = make_models(a.seed)
    for lab in label_cols:
        y_all = labels[lab].to_numpy()
        idx = {s: np.flatnonzero(~np.isnan(y_all) & (which == s)) for s in ("train", "val", "test")}
        ys = {s: y_all[i].astype(int) for s, i in idx.items()}
        for name in a.models:
            t1 = time.time()
            m = fit(name, models[name](), X[idx["train"]], ys["train"], X[idx["val"]], ys["val"])
            pr = m.predict_proba(X[idx["test"]])[:, 1]
            r = bootstrap_metrics(ys["test"], pr, subj[idx["test"]], a.bootstrap, a.seed)
            rows.append({"label": lab, "model": name, "test_rows": len(pr),
                         "test_positives": int(ys["test"].sum()),
                         "test_patients": len(np.unique(subj[idx["test"]])),
                         "prevalence": ys["test"].mean(), **r})
            print(f"  {lab:14s} {name:9s} AUROC {r['auroc']:.3f} [{r['auroc_lo']:.3f}-"
                  f"{r['auroc_hi']:.3f}]  AUPRC {r['auprc']:.3f} [{r['auprc_lo']:.3f}-"
                  f"{r['auprc_hi']:.3f}]  (prevalence {ys['test'].mean():.3f}, "
                  f"{time.time() - t1:.0f}s)", flush=True)
            if name == "lightgbm":
                imp = pd.Series(m.booster_.feature_importance("gain"), index=X_cols)
                importances.append(imp.rename(lab))

    a.out.mkdir(parents=True, exist_ok=True)
    tag = f"{a.data.name}_w{a.window}" + ("_outrel" if a.with_outcome_related else "")
    res = pd.DataFrame(rows)
    res.to_csv(a.out / f"baseline_{tag}.csv", index=False)
    if importances:
        imp = pd.concat(importances, axis=1)
        imp = imp / imp.sum()
        imp.to_csv(a.out / f"lightgbm_importance_{tag}.csv")
        for lab in imp.columns:
            top = imp[lab].sort_values(ascending=False).head(8)
            print(f"top LightGBM features for {lab}: " +
                  ", ".join(f"{k} ({v:.0%})" for k, v in top.items()))
    print(f"done in {(time.time() - t0) / 60:.1f} min -> {a.out / f'baseline_{tag}.csv'}")


if __name__ == "__main__":
    main()
