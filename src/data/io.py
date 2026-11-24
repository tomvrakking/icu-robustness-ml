"""Reading MIMIC tables; big event tables are streamed in chunks and filtered."""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

import pandas as pd

CHUNKSIZE = 5_000_000


def read_filtered(path: Path, usecols: list, itemids: Optional[set], time_cols: list,
                  where: Optional[Callable[[pd.DataFrame], pd.Series]] = None,
                  transform: Optional[Callable[[pd.DataFrame], pd.DataFrame]] = None,
                  ids: Optional[tuple] = None) -> pd.DataFrame:
    """Rows whose itemid is in `itemids` (None = all) and, optionally, where `where(chunk)`;
    `transform(chunk)` is applied per chunk (e.g. to drop unneeded text to save memory)."""
    # ids = (column, values): rows of other stays / patients are dropped chunk by chunk
    id_col, id_set = (ids[0], set(ids[1])) if ids is not None else (None, None)
    parts = []
    parquet = Path(str(path).replace(".csv.gz", ".parquet"))
    if parquet.exists():  # batch folder written by src.data.partition
        chunks = [pd.read_parquet(parquet, columns=usecols)]
    else:
        chunks = pd.read_csv(path, usecols=usecols, chunksize=CHUNKSIZE)
    for chunk in chunks:
        if itemids is not None:
            chunk = chunk[chunk["itemid"].isin(itemids)]
        if id_col is not None:
            chunk = chunk[chunk[id_col].isin(id_set)]
        if where is not None and len(chunk):
            chunk = chunk[where(chunk)]
        if transform is not None and len(chunk):
            chunk = transform(chunk)
        if len(chunk):
            parts.append(chunk)
    df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=usecols)
    for c in time_cols:
        df[c] = pd.to_datetime(df[c], format="ISO8601")  # some MIMIC times have fractional seconds
    return df
