"""Every robustness experiment in configs/robustness.yaml follows the same contract
(docs/adding-a-corruption.md). A new corruption is checked here automatically once it is
registered and has an experiment."""
import numpy as np
import pandas as pd
import pytest

from src.corruption import corruptions as C
from src.evaluation import robustness
from tests.helpers import CFG, sorted_, synthetic_hourly

EXPERIMENTS = robustness.load_experiments()
SETS = robustness.variable_sets(CFG, synthetic_hourly().columns)


def run(df, spec, level, seed=0):
    context = {"scales": C.fit_scales(df, SETS["measured"]),
               "clock": {s: 20.5 for s in df["stay_id"].unique()}}  # admitted at 20:30
    return C.apply(df, spec["corruption"], seed=seed, cfg=CFG,
                   **robustness.corruption_kwargs(spec, level, SETS, context))


@pytest.mark.parametrize("exp", list(EXPERIMENTS))
def test_every_experiment_follows_the_contract(exp):
    spec, df = EXPERIMENTS[exp], synthetic_hourly()
    before = df.copy()
    zero = run(df, spec, spec["levels"][0])
    assert spec["levels"][0] == 0, "the first level is the clean reference"
    pd.testing.assert_frame_equal(zero.data, sorted_(df).astype(zero.data.dtypes))
    for lev in spec["levels"][1:]:
        res = run(df, spec, lev)
        pd.testing.assert_frame_equal(df, before)  # the input is never changed in place
        assert list(res.data.columns) == list(sorted_(df).columns) and len(res.data) == len(df)
        assert res.mask.to_numpy().any(), f"{exp} at {lev} changed nothing"
        assert set(res.mask.columns) <= set(df.columns) - {"stay_id", "hour"}
        changed = ~np.isclose(res.data[res.mask.columns].to_numpy(dtype=float),
                              sorted_(df)[res.mask.columns].to_numpy(dtype=float), equal_nan=True)
        assert not (changed & ~res.mask.to_numpy()).any(), "a changed cell is not in the mask"
        pd.testing.assert_frame_equal(run(df.sample(frac=1, random_state=1), spec, lev).data,
                                      res.data)  # same seed, same result


def test_configured_experiments_use_registered_corruptions():
    for exp, spec in EXPERIMENTS.items():
        assert spec["corruption"] in C.CORRUPTIONS, exp
    assert set(robustness.default_experiments()) <= set(EXPERIMENTS)
    assert set(robustness.GROUPS["all"]) == set(EXPERIMENTS)
    with pytest.raises(ValueError, match="already registered"):
        C.register_corruption("spikes")(lambda df, **_: None)


def test_the_skeleton_is_found_but_not_run_and_says_what_to_write():
    assert "example_corruption" in C.CORRUPTIONS  # src/corruption/plugins/example_corruption.py
    assert "example_corruption" not in EXPERIMENTS  # commented out: not part of any run
    with pytest.raises(NotImplementedError, match="your corruption"):
        C.apply(synthetic_hourly(), "example_corruption", frac=0.1, seed=0, cfg=CFG)
