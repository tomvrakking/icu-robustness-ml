"""Every model in configs/models.yaml follows the same contract (docs/adding-a-model.md).

A new model is checked here automatically: register its class, add its settings to
configs/models.yaml, and this file runs it on invented data.
"""
import copy

import joblib
import numpy as np
import pytest

from src.models import registry
from src.data.dataset import Dataset
from src.features.featurizer import Featurizer
from tests.helpers import MCFG

# smaller budgets so the contract runs in seconds; a new model needs no entry here
FAST = {"lightgbm": {"n_estimators": 50}, "ebm": {"max_rounds": 50, "outer_bags": 2, "n_jobs": 1}}


def fast_settings(name: str) -> dict:
    s = copy.deepcopy(MCFG["models"][name])
    s.update(FAST.get(registry.class_name(name, s), {}))
    return s


@pytest.fixture(scope="module")
def matrices(data):
    ds = Dataset(data)
    feat = Featurizer(ds, MCFG["features"], 50)
    tr, va = ds.rows("vaso_4h", "train"), ds.rows("vaso_4h", "val")
    return (feat(ds.hourly, ds.static, tr), tr["y"].to_numpy(), tr["subject_id"].to_numpy(),
            feat(ds.hourly, ds.static, va), va["y"].to_numpy(), feat.names)


@pytest.mark.parametrize("name", list(MCFG["models"]))
def test_every_configured_model_follows_the_contract(name, matrices, tmp_path):
    X, y, pats, Xv, yv, names = matrices
    m = registry.make_model(name, fast_settings(name), seed=0)
    assert m.fit(X, y, Xv, yv, pats, names, w=np.ones(len(y)), w_val=np.ones(len(yv))) is m
    p = m.predict(Xv)
    assert p.shape == (len(Xv),) and np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
    assert isinstance(m.info, dict)
    assert all(len(c) == 3 and isinstance(c[0], str) for c in m.learning_curve())
    joblib.dump(m, tmp_path / "m.joblib")
    assert np.allclose(joblib.load(tmp_path / "m.joblib").predict(Xv), p)
    again = registry.make_model(name, fast_settings(name), seed=0).fit(X, y, Xv, yv, pats, names)
    assert np.allclose(again.predict(Xv), p), "same seed must give the same model"
    assert np.isfinite(m.predict(np.full_like(Xv[:5], np.nan))).all(), "all-missing rows"


def test_the_skeleton_is_found_but_not_run_and_says_what_to_write(matrices):
    X, y, pats, Xv, yv, names = matrices
    assert "example_model" in registry.available() and "example_model" not in MCFG["models"]
    with pytest.raises(NotImplementedError, match="training of your model"):
        registry.make_model("example_model", {}).fit(X, y, Xv, yv, pats, names)


def test_registry_finds_plugins_and_explains_mistakes():
    assert {"lr", "lightgbm", "ebm", "example_model"} <= set(registry.available())
    with pytest.raises(KeyError, match="lightgbm"):  # the message lists what exists
        registry.model_class("no_such_model")
    with pytest.raises(ValueError, match="already registered"):
        registry.register("lr")(type("Other", (registry.Model,), {}))
    with pytest.raises(ValueError, match="unknown models"):
        registry.check_names(MCFG, ["lr", "not_configured"])
    assert registry.class_name("lr_median", MCFG["models"]["lr_median"]) == "lr"
    assert registry.model_names(MCFG, ["all"]) == list(MCFG["models"])
    assert registry.model_names(MCFG, None) == MCFG["default_models"]


def test_settings_that_are_not_for_the_model_are_removed():
    m = registry.make_model("lr_masked", MCFG["models"]["lr_masked"], seed=3)
    assert m.seed == 3 and not hasattr(m, "mask_missing")


def test_display_has_a_label_and_colour_for_every_default_model():
    for name in MCFG["default_models"]:
        label, colour = registry.display(name)
        assert label != name and colour.startswith("#")
    assert registry.display("unknown_model") == ("unknown_model", None)


def test_an_empty_block_means_the_default_settings():
    from src.models.train import model_settings
    m = {"models": {"example_model": None}}  # `example_model:` with nothing under it
    assert model_settings(m, "example_model", "vaso_4h") == {}
    assert registry.make_model("example_model", None, seed=1).some_setting == 3
    registry.check_names(m, ["example_model"])
