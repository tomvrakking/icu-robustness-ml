"""Build cohort, hourly table, static table, labels and patient split.

    python -m src.data.build_dataset \
        --mimic-dir data/raw/mimic-iv-clinical-database-demo-2.2 \
        --out data/processed/demo [--config configs/data.yaml]

Outputs in --out (git-ignored, never share): stays, hourly, static, labels,
split (.parquet) + data_config.yaml (exact copy of the config used).
Prints aggregate statistics only.
"""
from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

from src.config import load_data_config

from .extract import apply_cohort, build_hourly, load_stays
from .labels import build_labels
from .split import make_split


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mimic-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--config", type=Path, default=None)
    a = p.parse_args()
    cfg = load_data_config(a.config)
    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    stays, counts = apply_cohort(load_stays(a.mimic_dir, cfg), cfg)
    print("cohort:")
    for name, n in counts:
        print(f"  {name:45s} {n:6d}")
    print(f"  -> {stays.subject_id.nunique()} patients")

    hourly = build_hourly(a.mimic_dir, stays, cfg)
    labels = build_labels(stays, cfg)
    split = make_split(stays, cfg.split["fractions"], cfg.split["seed"])

    stays.to_parquet(a.out / "stays.parquet", index=False)
    hourly.to_parquet(a.out / "hourly.parquet", index=False)
    stays[["stay_id", *cfg.static_variables]].to_parquet(a.out / "static.parquet", index=False)
    labels.to_parquet(a.out / "labels.parquet", index=False)
    split.to_parquet(a.out / "split.parquet", index=False)
    shutil.copy(cfg.path, a.out / "data_config.yaml")

    icu = hourly[hourly.hour >= 0]
    print(f"hourly rows: {len(hourly)} ({len(icu)} in ICU)")
    print("fraction of ICU hours with a measurement:")
    print(icu[cfg.dynamic_variables].notna().mean().round(3).to_string())
    print("split (patients / stays):")
    print(split.groupby("split").agg(patients=("subject_id", "nunique"),
                                     stays=("stay_id", "size")).to_string())
    print(f"prediction times: {len(labels)}")
    for c in cfg.label_columns:
        s = labels[c].dropna()
        print(f"  {c:15s} eligible={len(s):7d}  positive rate={s.mean():.4f}  "
              f"stays with event={labels.loc[labels[c] == 1, 'stay_id'].nunique()}")
    print(f"done in {time.time() - t0:.1f}s -> {a.out}")


if __name__ == "__main__":
    main()
