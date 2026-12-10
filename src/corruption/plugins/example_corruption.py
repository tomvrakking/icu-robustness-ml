"""EXAMPLE: the skeleton of an extra corruption. Empty on purpose; not part of any run.

How to add a corruption (docs/adding-a-corruption.md):
  1. Copy this file to src/corruption/plugins/<your_name>.py (every module here is imported
     automatically, except files starting with `_`).
  2. Change the name in @register_corruption("...") and fill in the function below.
  3. Add an experiment in configs/robustness.yaml (there is a commented `example_corruption:`
     block to copy); add its name to `run:` to run it by default.
  4. Check it:  python -m pytest tests/test_corruption_contract.py
     Run it:    python -m src.evaluation.robustness --data data/processed/demo \
                    --results data/results/demo --experiments <your_name>
"""
from __future__ import annotations

import numpy as np  # noqa: F401  (np, prepare, draw_cells, make_result, data_config: the
from src.corruption.corruptions import (  # noqa: F401   helpers used in the steps below)
    CorruptionResult, data_config, draw_cells, make_result, prepare, register_corruption)


@register_corruption("example_corruption")  # the name used as `corruption:` in robustness.yaml
def example_corruption(df, frac: float, variables=None, seed: int = 0, cfg=None,
                       **_) -> CorruptionResult:
    """Return a corrupted copy of the hourly table and a mask of the changed cells.

    df         hourly table: stay_id, hour, one column per variable (NaN = not measured).
               Never change it in place.
    frac       the experiment's `param` (name it as you like): the size of the corruption,
               0 = nothing changes (the clean reference of the curve).
    variables  the measured value variables when the experiment says `variables: measured`
               (yes/no flags left alone); None = all measured variables.
    seed       use it for every random draw: same seed, same result.
    scales     add `scales: dict = None` to the arguments to receive the training std of
               each variable, for changes sized in SDs (test statistics are never used).

    Typical steps:
      out, variables, mask, cfg = prepare(df, variables, data_config(cfg).measured_variables,
                                          cfg)          # sorted copy, columns, empty mask
      hits = draw_cells(out, variables, frac, np.random.default_rng(seed), None, cfg)
                                                        # a `frac` share of observed cells
      for v in variables:
          out.loc[hits[v], v] = ...                     # change the hit cells
          mask[v] = hits[v]                             # mark every changed cell
      return make_result(out, mask, "example_corruption", frac=frac, seed=seed,
                         variables=variables)
    Inputs built from readings (e.g. arterial_line) then follow automatically.
    """
    raise NotImplementedError("write your corruption here")

