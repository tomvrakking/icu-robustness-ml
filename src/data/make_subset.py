"""Copy a random subset of ICU patients into a smaller MIMIC-IV folder.

    python -m src.data.make_subset --mimic-dir data/raw/mimic-iv --out data/raw/mimic-iv-subset --patients 2000

All rows of the chosen patients are kept. The output contains real MIMIC data, keep it in data/.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import io
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

ICU_TABLES = ["icustays", "chartevents", "inputevents", "outputevents", "procedureevents"]
HOSP_TABLES = ["patients", "admissions", "labevents"]
COPY_TABLES = ["icu/d_items", "hosp/d_labitems"]


def _key_of(line: bytes, idx: int) -> bytes:
    """Value of column `idx` in a CSV line."""
    head = line.split(b",", idx + 1)
    if b'"' in b",".join(head[:idx + 1]):
        row = next(csv.reader([line.decode("utf-8", "replace")]))
        return row[idx].encode()
    return head[idx]


def filter_table(src: Path, dst: Path, column: str, keep: set) -> tuple:
    """Copies the rows whose `column` is in `keep`. Returns (rows read, rows kept)."""
    n_in = n_out = 0
    dst.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(src, "rb") as fi, gzip.open(dst, "wb", compresslevel=1) as fo:
        reader = io.BufferedReader(fi, buffer_size=1 << 22)
        header = reader.readline()
        fo.write(header)
        idx = header.rstrip(b"\r\n").split(b",").index(column.encode())
        buf = None
        for line in reader:
            if buf is not None:  # newline inside quotes
                buf += line
                if buf.count(b'"') % 2:
                    continue
                line, buf = buf, None
            elif line.count(b'"') % 2:
                buf = line
                continue
            n_in += 1
            if _key_of(line, idx) in keep:
                fo.write(line)
                n_out += 1
    return n_in, n_out


def full_cohort_summary(mimic_dir: Path, min_age: int = 18, min_hours: float = 4) -> None:
    """Prints cohort counts on the full data."""
    st = pd.read_csv(mimic_dir / "icu/icustays.csv.gz", parse_dates=["intime", "outtime"])
    pa = pd.read_csv(mimic_dir / "hosp/patients.csv.gz",
                     usecols=["subject_id", "anchor_age", "anchor_year"])
    ad = pd.read_csv(mimic_dir / "hosp/admissions.csv.gz", usecols=["hadm_id", "deathtime"],
                     parse_dates=["deathtime"])
    st = st.merge(pa, on="subject_id", how="left").merge(ad, on="hadm_id", how="left")
    age = st["anchor_age"] + (st["intime"].dt.year - st["anchor_year"])
    los = (st["outtime"] - st["intime"]) / pd.Timedelta(hours=1)
    print("FULL cohort (aggregate):")
    print(f"  ICU stays {len(st):7d}   patients {st.subject_id.nunique():6d}")
    st = st[age >= min_age]
    print(f"  adults    {len(st):7d}   patients {st.subject_id.nunique():6d}")
    st = st[los.loc[st.index] > min_hours]
    print(f"  stay > {min_hours:g} h {len(st):7d}   patients {st.subject_id.nunique():6d}")
    gap = (st["deathtime"] - st["outtime"]) / pd.Timedelta(hours=1)
    died = gap.notna()
    print(f"  stays ending in hospital death: {died.sum()} ({died.mean():.1%})")
    for tol in (0, 6, 24):
        n = (gap <= tol).sum()
        print(f"    death within {tol:2d} h of ICU discharge (or in ICU): {n:6d} ({n / len(st):.1%})")
    after = gap[gap > 0]
    if len(after):
        q = after.quantile([0.25, 0.5, 0.75]).round(1).tolist()
        print(f"    deaths after ICU discharge: {len(after)}, hours after discharge "
              f"(25/50/75 %): {q}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mimic-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--patients", type=int, default=2000, help="number of ICU patients to keep")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    t0 = time.time()

    full_cohort_summary(a.mimic_dir)

    stays = pd.read_csv(a.mimic_dir / "icu/icustays.csv.gz", usecols=["subject_id", "stay_id"])
    subjects = np.sort(stays["subject_id"].unique())
    n = min(a.patients, len(subjects))
    chosen = np.random.default_rng(a.seed).choice(subjects, n, replace=False)
    keep_stays = stays.loc[stays["subject_id"].isin(chosen), "stay_id"]
    keys = {"subject_id": {str(s).encode() for s in chosen},
            "stay_id": {str(s).encode() for s in keep_stays}}
    print(f"subset: {n} patients, {len(keep_stays)} ICU stays (seed {a.seed})")

    jobs = [(f"icu/{t}", "stay_id") for t in ICU_TABLES] + [(f"hosp/{t}", "subject_id")
                                                             for t in HOSP_TABLES]
    for name, col in jobs:
        src = a.mimic_dir / f"{name}.csv.gz"
        if not src.exists():
            print(f"  {name:22s} missing, skipped")
            continue
        t1 = time.time()
        n_in, n_out = filter_table(src, a.out / f"{name}.csv.gz", col, keys[col])
        print(f"  {name:22s} kept {n_out:10d} of {n_in:11d} rows  ({time.time() - t1:.0f}s)",
              flush=True)
    for name in COPY_TABLES:
        src = a.mimic_dir / f"{name}.csv.gz"
        if src.exists():
            (a.out / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(src, a.out / f"{name}.csv.gz")
    (a.out / "SUBSET.txt").write_text(
        f"Random subset of {a.mimic_dir}: {n} ICU patients, seed {a.seed}.\n"
        "Real MIMIC-IV rows: credentialed team members only, never commit or share.\n")
    print(f"done in {(time.time() - t0) / 60:.1f} min -> {a.out}")


if __name__ == "__main__":
    main()
