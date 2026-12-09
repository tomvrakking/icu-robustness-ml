# Adding a corruption

A corruption is a function that takes the hourly table (one row per stay and hour, NaN = not measured) and returns a corrupted copy plus a mask of the changed cells. An experiment in `configs/robustness.yaml` turns it into a robustness curve. The repo has an empty skeleton to start from, [`src/corruption/plugins/example_corruption.py`](../src/corruption/plugins/example_corruption.py). Its comments say what each argument holds and list the typical steps. A matching experiment is commented out in `configs/robustness.yaml`, so the skeleton is not part of any run.

## 1. Write the function

```bash
cp src/corruption/plugins/example_corruption.py src/corruption/plugins/my_corruption.py
```

```python
import numpy as np
from src.corruption.corruptions import (data_config, draw_cells, make_result, prepare,
                                        register_corruption)

@register_corruption("my_corruption")
def my_corruption(df, frac, variables=None, seed=0, cfg=None, **_):
    out, variables, mask, cfg = prepare(df, variables, data_config(cfg).measured_variables, cfg)
    hits = draw_cells(out, variables, frac, np.random.default_rng(seed), None, cfg)  # observed cells
    for v in variables:
        out.loc[hits[v], v] = ...       # change the hit cells
        mask[v] = hits[v]               # and mark every changed cell
    return make_result(out, mask, "my_corruption", frac=frac, seed=seed, variables=variables)
```

What you get:
- `prepare` returns a sorted copy of the table, the columns to corrupt and an empty mask.
- `draw_cells` picks a fraction of the observed cells with the given seed.
- To size changes in training standard deviations, add a `scales: dict = None` argument. The robustness step then passes the training std of each variable; test statistics are never used.
- To act on the time of day, add a `clock: dict = None` argument (stay_id -> clock hour of ICU admission, read from `stays.parquet`). Without that file the experiment is skipped with a message.
- Inputs built from readings, such as `arterial_line`, follow the corrupted readings automatically (`sync_flags`).

## 2. Add an experiment

```yaml
# configs/robustness.yaml
experiments:
  my_corruption:
    corruption: my_corruption
    param: frac                 # the argument that changes along the curve
    levels: [0, 0.1, 0.3]       # first level 0 = the clean reference
    extra: {}                   # fixed arguments
    variables: measured         # measured values only; or manual_and_labs, or a list [spo2]
    check_share: true           # `frac` is the share of values hit: checked in the sanity checks
    filterable: true            # changes values: --filter also scores after a plausibility filter
    title: My corruption (fraction of values)
```

Add the name to `run:`, or to a group under `groups:` (`basic`, `clinical`), to include it by default.

## 3. Check and run it

```bash
python -m pytest tests/test_corruption_contract.py
python -m src.evaluation.robustness --data data/processed/demo --results data/results/demo \
    --experiments my_corruption
```

The contract test checks, on invented data, that:
- level 0 changes nothing
- the input table is never changed in place
- every changed cell is in the mask
- the same seed gives the same result, whatever the row order.

The robustness step also prints the share of values hit against the requested `frac`.
