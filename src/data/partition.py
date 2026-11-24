"""Split the big MIMIC event files into one small folder per batch of stays.

Each big .csv.gz is read ONCE, as a stream; only needed items of the kept stays are written,
as parquet, to <cache>/batch_000/{icu,hosp}/<table>.parquet. The hourly table is then built
batch by batch, so memory does not grow with the number of patients.
Patient-level data: the cache must stay in the git-ignored data/ folder.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import time
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute  # noqa: F401  (pa.compute)
import pyarrow.csv as pc
import pyarrow.parquet as pq

from src.config import DataConfig

_T, _I, _F = pa.string(), pa.int64(), pa.float64()
_INTERVAL = {"stay_id": _I, "starttime": _T, "endtime": _T, "storetime": _T, "itemid": _I,
             "statusdescription": _T}
TABLES = {  # table -> columns kept
    "icu/chartevents": {"stay_id": _I, "charttime": _T, "storetime": _T, "itemid": _I,
                        "value": _T, "valuenum": _F},
    "hosp/labevents": {"subject_id": _I, "itemid": _I, "charttime": _T, "storetime": _T,
                       "valuenum": _F},
    "icu/outputevents": {"stay_id": _I, "charttime": _T, "storetime": _T, "itemid": _I, "value": _F},
    "icu/inputevents": {**_INTERVAL, "amount": _F, "amountuom": _T},
    "icu/procedureevents": _INTERVAL,
}
SOURCE_TABLE = {"chart": "icu/chartevents", "lab": "hosp/labevents"}


def needed_items(cfg: DataConfig) -> dict:
    """Item ids needed from chartevents / labevents, over ALL groups (on or off), so that one
    cache serves every variant. Other tables are small and kept whole."""
    specs = dict(cfg.measurements)
    for g in cfg.optional_groups.values():
        specs.update(g["variables"])
    out = {t: set() for t in SOURCE_TABLE.values()}
    for s in specs.values():
        t = SOURCE_TABLE.get(s["source"])
        if t:
            out[t] |= set(s.get("itemids", []))
            for ids in (s.get("components") or {}).values():
                out[t] |= set(ids)
    for s in (cfg.raw.get("static_chart_items") or {}).values():
        out["icu/chartevents"] |= set(s["itemids"])
    return out


def _fingerprint(mimic_dir: Path, stays: pd.DataFrame, cfg: DataConfig, batch_stays: int) -> str:
    files = {t: (mimic_dir / f"{t}.csv.gz").stat().st_size for t in TABLES}
    d = {"files": files, "items": {t: sorted(i) for t, i in needed_items(cfg).items()},
         "stays": hashlib.sha256(stays["stay_id"].to_numpy().tobytes()).hexdigest(),
         "batch": batch_stays, "columns": {t: list(c) for t, c in TABLES.items()}}
    return hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()


def batches_of(stays: pd.DataFrame, batch_stays: int) -> List[pd.DataFrame]:
    """Consecutive stays in stay_id order, so the final table is sorted by stay_id."""
    s = stays.sort_values("stay_id").reset_index(drop=True)
    return [s.iloc[i:i + batch_stays].reset_index(drop=True) for i in range(0, len(s), batch_stays)]


def partition(mimic_dir: Path, stays: pd.DataFrame, cfg: DataConfig, cache: Path,
              batch_stays: int, log=print) -> List[Path]:
    """Write the cache (or reuse it if made from the same files, stays and items)."""
    mimic_dir, cache = Path(mimic_dir), Path(cache)
    batches = batches_of(stays, batch_stays)
    dirs = [cache / f"batch_{k:03d}" for k in range(len(batches))]
    mark = _fingerprint(mimic_dir, stays, cfg, batch_stays)
    done = cache / "COMPLETE"
    if done.exists() and done.read_text() == mark:
        log("event cache: reused")
        return dirs
    if cache.exists():
        if any(cache.iterdir()) and not (cache / "EVENT_CACHE").exists():
            raise ValueError("the cache folder holds other files: choose an empty folder")
        shutil.rmtree(cache)
    for d in dirs:
        (d / "icu").mkdir(parents=True)
        (d / "hosp").mkdir()
    (cache / "EVENT_CACHE").write_text("made by src.data.partition; safe to delete\n")
    items = needed_items(cfg)
    for table, cols in TABLES.items():
        key = next(iter(cols))
        # which batches need which id (a patient's labs may be needed by several batches)
        pairs = pd.DataFrame({"id": np.concatenate([b[key].unique() for b in batches]),
                              "batch": np.repeat(range(len(batches)),
                                                 [b[key].nunique() for b in batches])})
        t0, n_in, n_out = time.time(), 0, 0
        n_in, n_out = _split_table(mimic_dir / f"{table}.csv.gz", cols, key, pairs, items.get(table),
                                   [d / f"{table}.parquet" for d in dirs], log)
        log(f"  {table}: {n_in / 1e6:.1f} M rows read, {n_out / 1e6:.1f} M kept "
            f"({time.time() - t0:.0f}s)")
    done.write_text(mark)
    return dirs


def _split_table(path, cols, key, pairs, items, targets, log, flush_rows=8_000_000) -> tuple:
    schema = pa.schema([(c, t) for c, t in cols.items()])
    writers = [pq.ParquetWriter(t, schema, compression="zstd") for t in targets]
    item_set = pa.array(sorted(items), pa.int64()) if items is not None else None
    ids = pa.array(pairs["id"].unique(), pa.int64())
    batch_of = pairs.rename(columns={"id": key})
    buffer, buffered, n_in, n_out, last = [], 0, 0, 0, time.time()

    def flush():
        nonlocal buffer, buffered
        if not buffer:
            return
        t = pa.concat_tables(buffer)
        pos = pd.DataFrame({key: t[key].to_numpy(), "row": np.arange(len(t))}).merge(batch_of, on=key)
        pos = pos.sort_values(["batch", "row"])
        for b, rows in pos.groupby("batch")["row"]:
            writers[b].write_table(t.take(pa.array(rows.to_numpy())))
        buffer, buffered = [], 0

    try:
        with pc.open_csv(path, read_options=pc.ReadOptions(block_size=64 << 20),
                         parse_options=pc.ParseOptions(newlines_in_values=True),
                         convert_options=pc.ConvertOptions(include_columns=list(cols),
                                                           column_types=cols,
                                                           strings_can_be_null=True)) as reader:
            for rb in reader:
                n_in += rb.num_rows
                t = pa.Table.from_batches([rb])
                keep = pa.compute.is_in(t[key], value_set=ids)
                if item_set is not None:
                    keep = pa.compute.and_(keep, pa.compute.is_in(t["itemid"], value_set=item_set))
                t = t.filter(keep)
                n_out += len(t)
                if len(t):
                    buffer.append(t)
                    buffered += len(t)
                if buffered >= flush_rows:
                    flush()
                if time.time() - last > 60:
                    log(f"    ... {n_in / 1e6:.0f} M rows read")
                    last = time.time()
        flush()
    finally:
        for w in writers:
            w.close()
    return n_in, n_out
