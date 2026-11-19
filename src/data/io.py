"""Reading MIMIC tables; big event tables are streamed in chunks and filtered."""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

import pandas as pd

CHUNKSIZE = 5_000_000


def read_filtered(path: Path, usecols: list, itemids: Optional[set], time_cols: list,
                  where: Optional[Callable[[pd.DataFrame], pd.Series]] = None,
                  transform: Optional[Callable[[pd.DataFrame], pd.DataFrame]] = None) -> pd.DataFrame:
    """Rows whose itemid is in `itemids` (None = all) and, optionally, where `where(chunk)`;
    `transform(chunk)` is applied per chunk (e.g. to drop unneeded text to save memory)."""
    parts = []
    for chunk in pd.read_csv(path, usecols=usecols, chunksize=CHUNKSIZE):
        if itemids is not None:
            chunk = chunk[chunk["itemid"].isin(itemids)]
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
