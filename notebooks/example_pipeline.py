"""Worked example on ONE made-up patient (no MIMIC data).

    python -m notebooks.example_pipeline
"""
import numpy as np
import pandas as pd

from src.corruption import corruptions as C
from src.config import load_data_config
from src.data.labels import build_labels

pd.set_option("display.width", 120)

# --- 1. A fake hourly table: one stay, 8 ICU hours, 2 variables -------------
hourly = pd.DataFrame({
    "stay_id":    [1] * 8,
    "hour":       list(range(8)),
    "heart_rate": [80, 82, 85, 90, 95, 100, 110, 120],
    "lactate":    [np.nan, 2.0, np.nan, np.nan, 3.5, np.nan, np.nan, 5.0],  # labs are sparse
})
print("1) Clean hourly table (NaN = not measured that hour)")
print(hourly.to_string(index=False), "\n")

# --- 2. Labels: stay of 8 h, vasopressor starts at hour 6.5 -----------------
stays = pd.DataFrame({"stay_id": [1], "los_hours": [8.0],
                      "vaso_event_hour": [6.5], "mortality_event_hour": [np.nan]})
print("2) Labels: one row per prediction hour T (uses only hours < T)")
print(build_labels(stays, load_data_config()).to_string(index=False))
print("   -> vaso at 6.5h: positive when 6.5 is in (T, T+H]; NaN from T=7 (already on vaso)\n")

# --- 3. Corruptions ----------------------------------------------------------
cols = ["heart_rate", "lactate"]
scales = {"heart_rate": 10.0, "lactate": 1.0}  # in practice: C.fit_scales(train_hourly)

examples = [
    ("random_missing", dict(frac=0.5, variables=cols)),
    ("block_missing", dict(hours=3, variables=["heart_rate"])),
    ("spikes", dict(frac=0.3, magnitude=5, scales=scales, variables=cols)),
    ("gaussian_noise", dict(sigma=0.5, scales=scales, variables=cols)),
]
for i, (name, params) in enumerate(examples, start=3):
    res = C.apply(hourly, name, seed=0, **params)
    show = res.data[["hour", *cols]].round(1).copy()
    show["changed"] = res.mask.apply(lambda r: ",".join(c for c in r.index if r[c]), axis=1)
    print(f"{i}) {name} {({k: v for k, v in params.items() if k not in ('scales', 'variables')})}")
    print(show.to_string(index=False), "\n")

# Same seed -> identical result (reproducible)
a = C.apply(hourly, "random_missing", frac=0.5, seed=42).data
b = C.apply(hourly, "random_missing", frac=0.5, seed=42).data
print("Same seed gives same corruption:", a.equals(b))
