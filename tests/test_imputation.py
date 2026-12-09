"""Iterative imputation and training with masked values, on invented data."""
import copy

import joblib
import numpy as np
import pandas as pd

from src.models.registry import make_model
from src.data.dataset import Dataset
from src.models.train import masked_hourly, run
from tests.helpers import MCFG, small


def correlated(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.normal(0, 1, n)
    X = np.column_stack([a, 2 * a + rng.normal(0, 0.05, n), rng.normal(0, 1, n)]).astype(np.float32)
    y = (a + rng.normal(0, 0.5, n) > 0).astype(float)
    return X, y, ["a__last", "b__last", "c__last"]


def test_iterative_fill_uses_correlated_features():
    X, y, names = correlated()
    holes = X.copy()
    holes[::2, 0] = np.nan
    m = make_model("lr", {"C": [1.0], "imputation": "iterative"}).fit(
        holes, y, holes[:500], y[:500], None, names)
    filled = m._impute(holes[::2])[:, 0]
    assert np.abs(filled - X[::2, 0]).mean() < 0.1          # median would be off by ~0.8
    assert m.flag_cols.tolist() == [0, 1, 2]                 # missing flags are kept


def test_iterative_imputation_with_a_row_cap_predicts():
    X, y, names = correlated()
    X[::3, 1] = np.nan
    m = make_model("lr", {"C": [1.0], "imputation": "iterative", "iterative_rows": 500}).fit(
        X, y, X[:200], y[:200], None, names)
    assert np.isfinite(m.predict(X)).all()


def test_masked_hourly_only_removes_measured_values_of_some_stays(data):
    ds = Dataset(data)
    stays = ds.split.loc[ds.split.split == "train", "stay_id"]
    setting = {"frac_stays": 0.5, "fracs": [0.5]}
    a, b = masked_hourly(ds, stays, setting, 0), masked_hourly(ds, stays, setting, 0)
    pd.testing.assert_frame_equal(a, b)                      # reproducible
    clean = ds.hourly[ds.hourly.stay_id.isin(stays)].sort_values(["stay_id", "hour"])
    assert len(a) == len(clean) and a.stay_id.nunique() == stays.nunique()
    seen = clean.groupby("stay_id")["map"].count()
    kept = a.groupby("stay_id")["map"].count() / seen
    hit = kept[kept < 1].index
    assert 0.3 < len(hit) / len(kept) < 0.7                  # about half of the stays
    lost = 1 - a[a.stay_id.isin(hit)]["map"].count() / seen[hit].sum()
    assert 0.4 < lost < 0.6                                  # and those lost about half
    assert not (a["map"].notna() & clean["map"].reset_index(drop=True).isna()).any()


def test_masked_and_iterative_variants_train_and_reload(data, tmp_path):
    ds = Dataset(data)
    m = small()
    m["models"]["lightgbm_masked"].update(n_estimators=50)
    names = ["lr", "lr_iterative", "lr_masked", "lightgbm_masked"]
    res = run(ds, m, tmp_path, names, ["vaso_4h"], False)
    assert list(res["model"]) == names and (res["auroc"] > 0.8).all()
    rows = ds.rows("vaso_4h", "val")
    for name in names:
        b = joblib.load(tmp_path / "vaso_4h" / name / "bundle.joblib")
        assert np.isfinite(b["model"].predict(b["featurizer"](ds.hourly, ds.static, rows))).all()
    # masking changes what the model learns, not the clean features it is scored on
    lr = joblib.load(tmp_path / "vaso_4h" / "lr" / "bundle.joblib")["model"]
    masked = joblib.load(tmp_path / "vaso_4h" / "lr_masked" / "bundle.joblib")["model"]
    assert not np.allclose(lr.model.coef_, masked.model.coef_)
    assert copy.deepcopy(MCFG) == MCFG



def test_the_iterative_imputer_works_in_double_precision(monkeypatch):
    # the features are float32; the imputer's regressions in float32 blew up (1e20, then
    # NaN) on the MIMIC-IV demo, where scales differ a lot and many columns are near-copies
    from sklearn.experimental import enable_iterative_imputer  # noqa: F401
    from sklearn.impute import IterativeImputer
    seen = []
    for name in ("fit", "transform"):
        orig = getattr(IterativeImputer, name)
        monkeypatch.setattr(IterativeImputer, name,
                            lambda self, X, *a, _o=orig, **k: seen.append(X.dtype) or _o(self, X, *a, **k))
    X, y, names = correlated()
    X[::3, 1] = np.nan
    m = make_model("lr", {"C": [1.0], "imputation": "iterative"}).fit(
        X, y, X[:200], y[:200], None, names)
    assert np.isfinite(m.predict(X)).all()
    assert seen and set(seen) == {np.dtype(np.float64)}  # fit and every transform
