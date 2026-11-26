"""Build cohort, hourly table, static table, labels and patient split.

    python -m src.data.build_dataset \
        --mimic-dir data/raw/mimiciv/3.1 \
        --out data/processed/full [--config configs/data.yaml] [--time-basis happened]

Outputs in --out (git-ignored, never share): stays, hourly, static, labels,
split (.parquet) + data_config.yaml (exact settings used).
Optional input groups (defaults in the config: treatments on, outcome_related off):
--disable treatments / --enable outcome_related.
Prints aggregate statistics only.
"""
from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from src.config import load_data_config

from .extract import add_events, apply_cohort, build_hourly, load_base_stays
from .labels import build_labels
from .partition import batches_of, partition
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
    p.add_argument("--sample-patients", type=int, default=None, metavar="N",
                   help="trial run on N random patients (seed from the config's split)")
    p.add_argument("--batch-stays", type=int, default=2000, help="stays processed at a time (memory)")
    p.add_argument("--cache", type=Path, default=None,
                   help="keep the split event files here and reuse them for other variants")
    a = p.parse_args()
    enable = a.enable + (["treatments"] if a.with_treatments else [])
    if a.sample_patients is not None and a.sample_patients < 1:
        p.error("--sample-patients must be at least 1")
    cfg = load_data_config(a.config).with_groups(enable=enable, disable=a.disable)
    if a.time_basis:
        cfg.raw["timing"]["time_basis"] = a.time_basis  # cfg is a private copy here
    print("time basis:", cfg.timing.get("time_basis", "entered"))
    print("optional input groups:", {g: s.get("enabled", False) for g, s in cfg.optional_groups.items()})
    print(f"inputs: {len(cfg.measured_variables)} measurements + {len(cfg.optional)} optional "
          f"+ {len(cfg.static_variables)} static")
    build(a.mimic_dir, a.out, cfg, a.sample_patients, a.batch_stays, a.cache)


def build(mimic_dir: Path, out: Path, cfg, sample_patients=None, batch_stays: int = 2000,
          cache: Path = None) -> None:
    """Build all tables batch by batch. Results do not depend on batch_stays.

    Event files are first split per batch into `cache` (reused by later builds; default: a
    temporary folder in `out`, deleted at the end)."""
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    # an interrupted build must not look like a finished one
    for f in ("hourly", "stays", "static", "labels", "split"):
        (out / f"{f}.parquet").unlink(missing_ok=True)

    base = load_base_stays(mimic_dir, cfg, sample_patients, cfg.split["seed"])
    event_cache = Path(cache) if cache else out / "_events"
    print(f"splitting event files ({len(base)} stays) ...", flush=True)
    dirs = partition(mimic_dir, base, cfg, event_cache, batch_stays,
                     log=lambda m: print(m, flush=True))

    all_stays, steps, writer, rows = [], None, None, 0
    sums = {}
    tmp = out / "hourly.parquet.tmp"
    try:
        for k, (b, d) in enumerate(zip(batches_of(base, batch_stays), dirs)):
            stays, counts = apply_cohort(add_events(d, b, cfg), cfg)
            steps = counts if steps is None else [(n, x + y) for (n, x), (_, y) in zip(steps, counts)]
            if len(stays) == 0:
                continue
            hourly = build_hourly(d, stays, cfg)
            table = pa.Table.from_pandas(hourly, preserve_index=False)
            writer = writer or pq.ParquetWriter(tmp, table.schema)
            writer.write_table(table)
            rows += len(hourly)
            icu = hourly[hourly.hour >= 0]
            for key, val in (("icu", len(icu)), ("seen", icu[cfg.dynamic_variables].notna().sum()),
                             ("non_zero", (icu[cfg.dynamic_variables].fillna(0) != 0).sum())):
                sums[key] = sums.get(key, 0) + val
            all_stays.append(stays)
            if (k + 1) % 5 == 0 or k + 1 == len(dirs):
                print(f"  hourly table: batch {k + 1}/{len(dirs)} ({time.time() - t0:.0f}s)", flush=True)
    finally:
        if writer is not None:
            writer.close()
    if not all_stays:
        raise ValueError("no stay left after the cohort rules")
    stays = pd.concat([s.dropna(axis=1, how="all") for s in all_stays],
                      ignore_index=True).reindex(columns=all_stays[0].columns)
    labels = build_labels(stays, cfg)
    split = make_split(stays, cfg.split["fractions"], cfg.split["seed"],
                       stratify=cfg.split.get("stratify"))

    stays.to_parquet(out / "stays.parquet", index=False)
    stays[["stay_id", *cfg.static_variables]].to_parquet(out / "static.parquet", index=False)
    labels.to_parquet(out / "labels.parquet", index=False)
    (out / "sample_patients.txt").write_text(f"{sample_patients or 'all'}\n")
    pd.DataFrame(steps, columns=["step", "stays"]).to_csv(out / "cohort_steps.csv", index=False)
    split.to_parquet(out / "split.parquet", index=False)
    # exact settings used (incl. --with-treatments)
    (out / "data_config.yaml").write_text(yaml.safe_dump(cfg.raw, sort_keys=False))
    tmp.rename(out / "hourly.parquet")  # last: its presence means the build finished
    if cache is None:
        shutil.rmtree(event_cache)

    print("cohort:")
    for name, n in steps:
        print(f"  {name:45s} {n:6d}")
    print(f"  -> {stays.subject_id.nunique()} patients")
    print(f"hourly rows: {rows} ({sums['icu']} in ICU)")
    print("fraction of ICU hours with a measurement:")
    seen, nz = sums["seen"] / sums["icu"], sums["non_zero"] / sums["icu"]
    print(seen[cfg.measured_variables].round(3).to_string())
    empty = [v for v in cfg.dynamic_variables if sums["seen"][v] == 0]
    print("inputs never recorded (check their item ids):", empty or "none")
    print(f"split (patients / stays / patients with an event), stratify={cfg.split.get('stratify')}:")
    ev = stays.set_index("stay_id")[[f"{o}_event_hour" for o in cfg.outcomes]].notna().any(axis=1)
    sp = split.assign(event=split["stay_id"].map(ev))
    print(sp.groupby("split").agg(patients=("subject_id", "nunique"), stays=("stay_id", "size"),
                                  patients_with_event=("event", lambda e: sp.loc[e.index][e]
                                                       ["subject_id"].nunique())).to_string())
    if cfg.optional:
        print("optional inputs, fraction of ICU hours:")
        print(pd.DataFrame({"recorded": seen[cfg.optional].round(3),
                            "non_zero": nz[cfg.optional].round(3)}).to_string())
    print("static inputs available (fraction of stays):")
    print(stays[cfg.static_variables].notna().mean().round(2).to_string())
    print(f"prediction times: {len(labels)}")
    for c in cfg.label_columns:
        s = labels[c].dropna()
        print(f"  {c:15s} eligible={len(s):7d}  positive rate={s.mean():.4f}  "
              f"stays with event={labels.loc[labels[c] == 1, 'stay_id'].nunique()}")
    print(f"done in {time.time() - t0:.1f}s -> {out}")


if __name__ == "__main__":
    main()
