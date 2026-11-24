"""Build cohort, hourly table, static table, labels and patient split.

    python -m src.data.build_dataset \
        --mimic-dir data/raw/mimic-iv-clinical-database-demo-2.2 \
        --out data/processed/demo [--config configs/data.yaml] [--time-basis happened]

Outputs in --out (git-ignored, never share): stays, hourly, static, labels,
split (.parquet) + data_config.yaml (exact settings used).
Optional input groups (defaults in the config: both on): --disable treatments /
--disable outcome_related, or --enable to switch a group back on.
Prints aggregate statistics only.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd
import yaml

from src.config import load_data_config

from .extract import apply_cohort, build_hourly, load_stays
from .labels import build_labels
from .split import make_split


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mimic-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--config", type=Path, default=None)
    p.add_argument("--enable", action="append", default=[], metavar="GROUP",
                   help="switch on an optional input group (e.g. treatments)")
    p.add_argument("--disable", action="append", default=[], metavar="GROUP",
                   help="switch off an optional input group (e.g. outcome_related)")
    p.add_argument("--with-treatments", action="store_true", help="same as --enable treatments")
    p.add_argument("--time-basis", choices=["entered", "happened"], default=None,
                   help="when records count: entered (typed in, default) or happened")
    a = p.parse_args()
    enable = a.enable + (["treatments"] if a.with_treatments else [])
    cfg = load_data_config(a.config).with_groups(enable=enable, disable=a.disable)
    if a.time_basis:
        cfg.raw["timing"]["time_basis"] = a.time_basis  # cfg is a private copy here
    print("time basis:", cfg.timing.get("time_basis", "entered"))
    print("optional input groups:", {g: s.get("enabled", False) for g, s in cfg.optional_groups.items()})
    print(f"inputs: {len(cfg.measured_variables)} measurements + {len(cfg.optional)} optional "
          f"+ {len(cfg.static_variables)} static")
    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    stays, counts = apply_cohort(load_stays(a.mimic_dir, cfg), cfg)
    print("cohort:")
    for name, n in counts:
        print(f"  {name:45s} {n:6d}")
    print(f"  -> {stays.subject_id.nunique()} patients")

    hourly = build_hourly(a.mimic_dir, stays, cfg)
    labels = build_labels(stays, cfg)
    split = make_split(stays, cfg.split["fractions"], cfg.split["seed"],
                       stratify=cfg.split.get("stratify"))

    stays.to_parquet(a.out / "stays.parquet", index=False)
    hourly.to_parquet(a.out / "hourly.parquet", index=False)
    stays[["stay_id", *cfg.static_variables]].to_parquet(a.out / "static.parquet", index=False)
    labels.to_parquet(a.out / "labels.parquet", index=False)
    split.to_parquet(a.out / "split.parquet", index=False)
    # exact settings used (incl. --with-treatments)
    (a.out / "data_config.yaml").write_text(yaml.safe_dump(cfg.raw, sort_keys=False))

    icu = hourly[hourly.hour >= 0]
    print(f"hourly rows: {len(hourly)} ({len(icu)} in ICU)")
    print("fraction of ICU hours with a measurement:")
    print(icu[cfg.measured_variables].notna().mean().round(3).to_string())
    print(f"split (patients / stays / patients with an event), stratify={cfg.split.get('stratify')}:")
    ev = stays.set_index("stay_id")[[f"{o}_event_hour" for o in cfg.outcomes]].notna().any(axis=1)
    sp = split.assign(event=split["stay_id"].map(ev))
    print(sp.groupby("split").agg(patients=("subject_id", "nunique"), stays=("stay_id", "size"),
                                  patients_with_event=("event", lambda e: sp.loc[e.index][e]
                                                       ["subject_id"].nunique())).to_string())
    if cfg.optional:
        print("optional inputs, fraction of ICU hours:")
        rec = icu[cfg.optional].notna().mean().round(3).rename("recorded")
        nz = (icu[cfg.optional].fillna(0) != 0).mean().round(3).rename("non_zero")
        print(pd.concat([rec, nz], axis=1).to_string())
    print("static inputs available (fraction of stays):")
    print(stays[cfg.static_variables].notna().mean().round(2).to_string())
    print(f"prediction times: {len(labels)}")
    for c in cfg.label_columns:
        s = labels[c].dropna()
        print(f"  {c:15s} eligible={len(s):7d}  positive rate={s.mean():.4f}  "
              f"stays with event={labels.loc[labels[c] == 1, 'stay_id'].nunique()}")
    print(f"done in {time.time() - t0:.1f}s -> {a.out}")


if __name__ == "__main__":
    main()
