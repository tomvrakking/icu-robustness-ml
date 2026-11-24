"""Check the downloaded MIMIC-IV files before a long run (prints no patient data).

    python -m src.data.check_raw --mimic-dir data/raw/mimiciv/3.1

Files present and complete, expected columns, and every item id of configs/data.yaml present
in the MIMIC dictionaries (d_items, d_labitems).
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
from pathlib import Path

import pandas as pd

from src.config import DataConfig, load_data_config

from .partition import TABLES

SMALL = {"icu/icustays": ["subject_id", "hadm_id", "stay_id", "first_careunit", "intime", "outtime"],
         "hosp/patients": ["subject_id", "gender", "anchor_age", "anchor_year"],
         "hosp/admissions": ["hadm_id", "admittime", "edregtime", "deathtime", "admission_type",
                             "admission_location"],
         "icu/d_items": ["itemid", "label", "linksto"], "hosp/d_labitems": ["itemid", "label"]}


def _checksums(mimic_dir: Path) -> dict:
    f = mimic_dir / "SHA256SUMS.txt"
    if not f.exists():
        return {}
    return {line.split()[1]: line.split()[0] for line in f.read_text().splitlines() if line.strip()}


def _sha(path: Path) -> str:
    d = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            d.update(block)
    return d.hexdigest()


def check_files(mimic_dir: Path) -> list:
    problems, sums = [], _checksums(mimic_dir)
    if not sums:
        print("no SHA256SUMS.txt: completeness is NOT checked")
    for table, cols in {**SMALL, **TABLES}.items():
        f = mimic_dir / f"{table}.csv.gz"
        if not f.exists():
            problems.append(f"{table}: file missing")
            continue
        with gzip.open(f, "rt") as g:
            header = next(csv.reader(g), [])
        missing = [c for c in cols if c not in header]
        if missing:
            problems.append(f"{table}: columns missing {missing}")
        want = sums.get(f"{table}.csv.gz")
        if want and _sha(f) != want:
            problems.append(f"{table}: file incomplete or damaged (wrong checksum), download again")
        elif sums and not want:
            problems.append(f"{table}: not listed in SHA256SUMS.txt")
    return problems


def check_items(mimic_dir: Path, cfg: DataConfig) -> list:
    """Item ids of the config that the dictionaries do not know, or know in another table."""
    d = pd.read_csv(mimic_dir / "icu/d_items.csv.gz", usecols=["itemid", "linksto"])
    linksto = d.set_index("itemid")["linksto"].to_dict()
    labs = set(pd.read_csv(mimic_dir / "hosp/d_labitems.csv.gz", usecols=["itemid"])["itemid"])
    table = {"chart": "chartevents", "output": "outputevents", "input": "inputevents",
             "procedure": "procedureevents"}
    specs = dict(cfg.measurements)
    for g in cfg.optional_groups.values():
        specs.update(g["variables"])
    for n, s in (cfg.raw.get("static_chart_items") or {}).items():
        specs[n] = {**s, "source": "chart"}
    for n, o in cfg.outcomes.items():
        if o.get("itemids"):
            specs[f"outcome {n}"] = {"source": "input", "itemids": o["itemids"]}
    problems = []
    for name, s in specs.items():
        ids = list(s.get("itemids", []))
        for comp in (s.get("components") or {}).values():
            ids += comp
        # `subtract` items (irrigant in) come from outputevents as well
        for i in ids + list(s.get("subtract", [])):
            if s["source"] == "lab":
                if i not in labs:
                    problems.append(f"{name}: lab item {i} not in d_labitems")
            elif i not in linksto:
                problems.append(f"{name}: item {i} not in d_items")
            elif linksto[i] != table[s["source"]]:
                problems.append(f"{name}: item {i} is in {linksto[i]}, not {table[s['source']]}")
    return problems


def check(mimic_dir: Path, cfg: DataConfig) -> tuple:
    """(problems that must be fixed, warnings about item ids)"""
    problems = check_files(Path(mimic_dir))
    return problems, ([] if problems else check_items(Path(mimic_dir), cfg))


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--mimic-dir", type=Path, required=True)
    a.add_argument("--config", type=Path, default=None)
    a = a.parse_args()
    problems, warnings = check(a.mimic_dir, load_data_config(a.config))
    for w in warnings:
        print("WARNING", w)
    for p in problems:
        print("PROBLEM", p)
    print("files:", "NOT OK" if problems else "OK", "| item ids:",
          "not checked" if problems else f"{len(warnings)} warnings")
    raise SystemExit(1 if problems else 0)


if __name__ == "__main__":
    main()
