"""Tuning patients, per-task settings, src.models.tune and the seed summary, on invented data."""
import copy

import numpy as np
import pandas as pd
import pytest
import yaml

from src.models.registry import Model, register
from src.data.dataset import Dataset
from src.models.train import fit_and_tuning_rows, model_settings, run, tuning_patients
from src.config import deep_merge, load_tuning_config
from src.models.tune import Scorer, choose, tune
from tests.helpers import small


@register("small_tree")  # a model outside the built-in searches, tuned by a grid
class SmallTree(Model):
    def __init__(self, max_depth=3, min_samples_leaf=20, seed=0):
        self.max_depth, self.min_samples_leaf, self.seed = max_depth, min_samples_leaf, seed

    def fit(self, X, y, X_val, y_val, patients, names, w=None, w_val=None):
        # a tree accepts NaN; HistGradientBoosting fails on all-NaN columns in scikit-learn 1.9
        from sklearn.tree import DecisionTreeClassifier
        self.model = DecisionTreeClassifier(
            max_depth=self.max_depth, min_samples_leaf=self.min_samples_leaf,
            random_state=self.seed).fit(X, y, sample_weight=w)
        self.info = {}
        return self

    def predict(self, X):
        return self.model.predict_proba(X)[:, 1]


def quick():
    return load_tuning_config(quick=True)


def test_tuning_patients_come_from_training_only(data):
    ds = Dataset(data)
    m = small()
    held = tuning_patients(ds, 0.2, 0)
    train = set(ds.split.loc[ds.split.split == "train", "subject_id"])
    assert held < train and held == tuning_patients(ds, 0.2, 0) and held != tuning_patients(ds, 0.2, 1)
    assert len(held) == round(0.2 * len(train))
    m["training"]["tuning_patients"] = 0.2
    tr, tune_rows = fit_and_tuning_rows(ds, "vaso_4h", m, 0)
    assert set(tune_rows.subject_id) <= held and not set(tr.subject_id) & held
    assert set(tr.subject_id) | set(tune_rows.subject_id) <= train
    m["training"]["tuning_patients"] = None  # old behaviour: tune on validation
    _, val = fit_and_tuning_rows(ds, "vaso_4h", m, 0)
    assert set(val.subject_id) <= set(ds.split.loc[ds.split.split == "val", "subject_id"])


def test_validation_data_no_longer_changes_the_model(data, tmp_path):
    import joblib
    ds = Dataset(data)
    m = small()
    m["models"]["lr"]["C"] = [1e-4, 1e-2, 1.0]
    run(ds, m, tmp_path / "a", ["lr", "lightgbm"], ["vaso_4h"], False)
    val = ds.hourly["stay_id"].isin(ds.split.loc[ds.split.split == "val", "stay_id"])
    ds.hourly.loc[val, "map"] = 500.0
    run(ds, m, tmp_path / "b", ["lr", "lightgbm"], ["vaso_4h"], False)
    a, b = (joblib.load(tmp_path / x / "vaso_4h" / "lr" / "bundle.joblib")["model"] for x in "ab")
    assert np.array_equal(a.model.coef_, b.model.coef_) and a.info == b.info
    a, b = (joblib.load(tmp_path / x / "vaso_4h" / "lightgbm" / "bundle.joblib")["model"] for x in "ab")
    assert a.info == b.info


def test_per_task_settings(data, tmp_path):
    m = small()
    m["models"]["lr"]["per_task"] = {"vaso_4h": {"C": [1e-6]}}
    assert model_settings(m, "lr", "vaso_4h")["C"] == [1e-6]
    assert model_settings(m, "lr", "mortality_24h")["C"] == m["models"]["lr"]["C"]
    assert "per_task" not in model_settings(m, "lr", "vaso_4h")
    run(Dataset(data), m, tmp_path, ["lr"], ["vaso_4h"], False)


def test_simplest_within_noise_is_kept():
    rng = np.random.default_rng(0)
    noise = rng.normal(0, 0.01, 200)
    t = [{"skill": 0.500, "boot": 0.500 + noise, "k": 2},
         {"skill": 0.498, "boot": 0.498 + noise * 1.5, "k": 1},   # within noise, simpler
         {"skill": 0.400, "boot": 0.400 + noise, "k": 0}]          # clearly worse
    assert choose(t, key=lambda c: c["k"]) == 1
    assert [c["within_noise"] for c in t] == [True, True, False]
    same = [{"skill": 0.5, "boot": 0.5 + noise, "k": 2}, {"skill": 0.45, "boot": 0.45 + noise, "k": 1}]
    assert choose(same, key=lambda c: c["k"]) == 0                # paired: a fixed gap is real


def test_scorer_skill_is_zero_for_the_event_rate_and_paired():
    rng = np.random.default_rng(1)
    pats = np.repeat(np.arange(50), 20)
    y = (rng.random(1000) < 0.2).astype(float)
    s = Scorer(set(pats), 50, 0)
    s.add_task("t", y, pats, y.mean())
    assert s("t", np.full(1000, y.mean()))["skill"] == pytest.approx(0, abs=1e-12)
    good = s("t", np.clip(y * 0.8 + 0.1, 0, 1))
    assert good["skill"] > 0.5 and good["boot"].shape == (50,)


def test_tune_writes_a_config_that_train_uses(data, tmp_path):
    from src.evaluation import robustness, seeds
    ds = Dataset(data)
    m = small()
    # a plugin model with a grid of its own
    m["models"]["small_tree"] = {}
    tq = quick()
    tq["models"]["small_tree"] = {"search": "grid", "fit_rows": 5000,
                                  "grid": {"max_depth": [2, 4], "min_samples_leaf": [200, 50]}}
    best = tune(ds, m, tq, tmp_path / "tuning", ["vaso_4h", "mortality_24h"])
    for f in ("features", "lr", "lightgbm", "ebm", "recheck"):
        t = pd.read_csv(tmp_path / "tuning" / f"{f}.csv")
        assert len(t) and "boot" not in t and "stay_id" not in t
    loaded = yaml.safe_load((tmp_path / "tuning" / "best.yaml").read_text())
    assert loaded == best and copy.deepcopy(m) != loaded
    assert set(loaded["models"]["lightgbm_masked"]["per_task"]) == {"vaso_4h", "mortality_24h"}
    assert loaded["models"]["lr_masked"]["mask_missing"] == m["models"]["lr_masked"]["mask_missing"]
    assert loaded["features"]["window_hours"] in quick()["features"]["window_hours"]
    # a plugin model with a grid in tuning.yaml is searched and gets its own per-task choice
    grid = tq["models"]["small_tree"]["grid"]
    combos = int(np.prod([len(v) for v in grid.values()]))
    assert len(pd.read_csv(tmp_path / "tuning" / "small_tree.csv")) == 2 * combos  # 2 tasks
    for task in ("vaso_4h", "mortality_24h"):
        assert loaded["models"]["small_tree"]["per_task"][task]["max_depth"] in grid["max_depth"]

    models = ["lr", "lightgbm", "ebm", "lr_masked"]
    run(ds, m, tmp_path / "before", models, ["vaso_4h"], False)
    for s in (0, 1):
        res = run(ds, deep_merge(loaded, {"seed": s}), tmp_path / f"seed{s}", models, ["vaso_4h"], False)
        assert (res["auroc"] > 0.8).all() and (res["seed"] == s).all()
        robustness.main(["--data", str(data), "--results", str(tmp_path / f"seed{s}"),
                         "--bootstrap", "10", "--experiments", "random_missing"])
    seeds.main(["--runs", str(tmp_path / "seed0"), str(tmp_path / "seed1"),
                "--before", str(tmp_path / "before"), "--out", str(tmp_path / "final")])
    s = pd.read_csv(tmp_path / "final" / "seeds_metrics_val.csv")
    assert len(s) == 4 and (s["seeds"] == 2).all() and s["auroc_gain"].notna().all()
    r = pd.read_csv(tmp_path / "final" / "seeds_robustness_val.csv")
    clean = r[(r.level == 0) & (r.rows == "all")]
    assert (r["n_draws"] == 2).all() and (clean["auroc_delta"].abs() < 1e-9).all()
    assert (tmp_path / "final" / "seeds_robustness_auroc_val.png").exists()

    info = pd.read_csv(tmp_path / "seed0" / "training_info.csv")
    assert list(info["model"]) == models and (info["train_seconds"] >= 0).all()
    assert info.loc[info.model == "lr", "chosen_C"].notna().all()
    assert info.loc[info.model == "lightgbm", "chosen_trees"].notna().all()
    curves = pd.read_csv(tmp_path / "seed0" / "learning_curves.csv")
    assert set(curves["x_kind"]) == {"C", "trees"} and "stay_id" not in curves
    trees = curves[curves.model == "lightgbm"]
    assert len(trees) >= info.loc[info.model == "lightgbm", "chosen_trees"].iloc[0]

    from src.visualization import tuning as figures
    figures.main(["--tuning", str(tmp_path / "tuning"), "--results", str(tmp_path / "seed0")])
    made = {f.name for f in (tmp_path / "tuning" / "figures").glob("*.png")}
    assert made == {"tuning_features.png", "tuning_lr.png", "tuning_lightgbm.png", "tuning_ebm.png",
                    "tuning_small_tree.png", "learning_curves_trees.png", "learning_curves_C.png"}


def test_tune_refuses_to_tune_on_validation(data, tmp_path):
    m = small()
    m["training"]["tuning_patients"] = None
    with pytest.raises(SystemExit):
        tune(Dataset(data), m, quick(), tmp_path, ["vaso_4h"])


def test_each_search_names_a_model_block_and_a_known_search():
    from src.models.tune import SEARCHES, searches_of
    m = small()
    with pytest.raises(SystemExit, match="not in the models config"):
        searches_of(m, {"models": {"nope": {"search": "grid", "grid": {"a": [1]}}}})
    with pytest.raises(SystemExit, match="unknown search 'magic'"):
        searches_of(m, {"models": {"lr": {"search": "magic"}}})
    assert searches_of(m, {"models": {}}) == {}
    assert set(searches_of(m, quick())) == {"lr", "lightgbm", "ebm"}
    assert {"c_path", "halving", "grid"} <= set(SEARCHES)


def test_a_variant_takes_the_choice_of_its_class_unless_it_has_its_own():
    from src.models.tune import best_config
    m = small()
    best = best_config(m, {"window_hours": 24}, {"lr": {"t": {"C": [1]}}, "lr_masked": {}})
    assert best["models"]["lr_median"]["per_task"] == {"t": {"C": [1]}}  # class lr
    assert best["models"]["lr_masked"]["per_task"] == {"t": {"C": [1]}}  # own search found nothing
    best = best_config(m, {"window_hours": 24}, {"lr": {"t": {"C": [1]}}, "lr_masked": {"t": {"C": [2]}}})
    assert best["models"]["lr_masked"]["per_task"] == {"t": {"C": [2]}}


def test_tuning_skips_the_tasks_training_would_skip(data, capsys):
    from src.models.tune import Rows
    m = small()
    m["training"]["min_event_patients"] = 10 ** 6
    assert Rows(Dataset(data), m, ["vaso_4h"], 1000, 0).parts == {}
    assert "vaso_4h: SKIPPED" in capsys.readouterr().out
