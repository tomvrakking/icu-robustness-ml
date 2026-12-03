"""Candidate item search, on invented data."""
import numpy as np
import pandas as pd
import yaml

from src.features.discover import candidate_events, rank_candidates
from src.models.train import DEFAULT_MODEL_CONFIG

from .fake_mimic import T0, h, write_fake_mimic
from .test_data import base_cfg, build


def test_candidates_skip_inputs_and_follow_the_timing(tmp_path):
    root = write_fake_mimic(tmp_path / "mimic",
                            extra_chart=[(100, h(T0, 5.5), 999001, 7.0), (100, h(T0, -2), 999001, 1.0)],
                            extra_lab=[(1, h(T0, -3.5), h(T0, -3.2), 999002, 3.0),
                                       (1, h(T0, 6.0), h(T0, 7.4), 999002, 5.0)])
    cfg = base_cfg()
    stays, _, _ = build(root, cfg)
    chart = candidate_events(root, stays, cfg, "chart")
    assert set(chart["itemid"]) == {999001}                      # heart rate etc. are inputs already
    assert chart[["stay_id", "hour", "valuenum"]].values.tolist() == [[100, 5, 7.0]]  # before ICU dropped
    lab = candidate_events(root, stays, cfg, "lab")
    assert set(lab["itemid"]) == {999002}
    assert sorted(lab["hour"]) == [-4, 7]                        # counted from the storetime
    assert len(candidate_events(root, stays, cfg, "chart", skip_items={999001})) == 0


def test_ranking_finds_the_useful_candidate():
    rng = np.random.default_rng(0)
    lgb = {**yaml.safe_load(DEFAULT_MODEL_CONFIG.read_text())["models"]["lightgbm"],
           "n_estimators": 200, "min_child_samples": 20, "n_jobs": 2}  # all cores hang on login nodes

    def data(n):
        X = rng.normal(size=(n, 6)).astype(np.float32)  # base, then 2 candidates x (last, since)
        y = (X[:, 2] + 0.3 * rng.normal(size=n) > 1).astype(int)
        return X, y

    (X, y), (Xs, ys), (Xv, yv) = data(4000), data(2000), data(2000)
    names = ["b0", "b1", "good__last", "good__since", "noise__last", "noise__since"]
    rows = pd.DataFrame({"stay_id": np.arange(len(yv)), "pred_hour": 4, "subject_id": np.arange(len(yv)) // 5,
                         "y": yv})
    out, _, _ = rank_candidates(X, y, Xs, ys, Xv, rows, names, {"good": [2, 3], "noise": [4, 5]},
                                lgb, seed=0, top=2, n_bootstrap=50, log=lambda m: None)
    out = out.set_index("variable")
    assert out.loc["good", "auroc_drop"] > 0.2 > abs(out.loc["noise", "auroc_drop"])
    assert out.loc["good", "auroc_drop_lo"] > 0                  # CI excludes 0 for the useful one
    assert out.loc["noise", "auroc_drop_lo"] < 0 < out.loc["noise", "auroc_drop_hi"]
    assert out.loc["good", "value_share"] > 0.9
