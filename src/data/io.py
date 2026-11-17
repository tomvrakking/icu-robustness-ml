"""Reading MIMIC tables; big event tables are streamed in chunks and filtered on item id."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

CHUNKSIZE = 5_000_000


def read_filtered(path: Path, usecols: list, itemids: set, time_cols: list) -> pd.DataFrame:
    parts = []
    for chunk in pd.read_csv(path, usecols=usecols, chunksize=CHUNKSIZE):
        chunk = chunk[chunk["itemid"].isin(itemids)]
        if len(chunk):
            parts.append(chunk)
    df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=usecols)
    for c in time_cols:
        df[c] = pd.to_datetime(df[c])
    return df
