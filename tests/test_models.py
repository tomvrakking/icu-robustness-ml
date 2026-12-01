"""Features, metrics and models, on invented data."""
import copy

import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from src.config import load_data_config
from src.evaluation.leakage_checks import future_blanked
from src.evaluation.metrics import evaluate, point_metrics
from src.features.summary import StaticEncoder, build_features, feature_names
from src.models.train import DEFAULT_MODEL_CONFIG, Dataset, Featurizer, cap_rows, run

MCFG = yaml.safe_load(DEFAULT_MODEL_CONFIG.read_text())
S = {**MCFG["features"], "history_stats": ["mean", "min", "max", "count"]}


def toy(n_stays=5, seed=0):
    rng = np.random.default_rng(seed)
    parts = []
    for s in range(n_stays):
        h = np.arange(-int(rng.integers(0, 30)), int(rng.integers(8, 70)))
        x = rng.normal(80, 10, len(h))
        x[rng.random(len(h)) < 0.6] = np.nan
        parts.append(pd.DataFrame({"stay_id": s * 10 + 1, "hour": h, "hr": x, "never": np.nan}))
    return pd.concat(parts, ignore_index=True)


def keys_of(hourly, first=4):
    last = hourly.groupby("stay_id").hour.max()
    return pd.DataFrame([(s, t) for s, l in last.items() for t in range(first, l + 1)],
                        columns=["stay_id", "pred_hour"])


@pytest.mark.parametrize("window", [1, 5, 24])
@pytest.mark.parametrize("history", [True, False])
def test_features_match_a_slow_reference(window, history):
    s = {**S, "window_hours": window, "full_history": history}
    h = toy()
    keys = keys_of(h).sample(frac=1, random_state=1).reset_index(drop=True)  # any order
    X = pd.DataFrame(build_features(h, keys, ["hr", "never"], s, chunk_stays=2),
                     columns=feature_names(["hr", "never"], s))
    for i, k in keys.iterrows():
        past = h[(h.stay_id == k.stay_id) & (h.hour < k.pred_hour)]
        win = past[past.hour >= k.pred_hour - window].dropna(subset=["hr"])
        obs = past.dropna(subset=["hr"])
        src = obs if history else win
        v, w = obs.hr, win.hr
        want = {"last": src.hr.iloc[-1] if len(src) else np.nan,
                "since": k.pred_hour - src.hour.iloc[-1] if len(src) else np.nan,
                "wmean": w.mean(), "wmin": w.min(), "wmax": w.max(), "wcount": len(w),
                "wdelta": w.iloc[-1] - w.iloc[0] if len(w) else np.nan}
        if history:
            want.update(hmean=v.mean(), hmin=v.min(), hmax=v.max(), hcount=len(v))
        for name, val in want.items():
            assert X.loc[i, f"hr__{name}"] == pytest.approx(val, abs=1e-3, nan_ok=True), name
        assert X.loc[i, "icu_hour"] == k.pred_hour
        assert X.loc[i, "hours_since_arrival"] == k.pred_hour - h[h.stay_id == k.stay_id].hour.min()
    assert X["never__last"].isna().all() and (X["never__wcount"] == 0).all()


@pytest.mark.parametrize("history", [True, False])
def test_hold_blanks_old_last_values(history):
    s = {**S, "window_hours": 5, "full_history": history}
    h, names = toy(), feature_names(["hr"], s)
    keys = keys_of(h)
    free = pd.DataFrame(build_features(h, keys, ["hr"], s), columns=names)
    held = pd.DataFrame(build_features(h, keys, ["hr"], s, hold_hours={"hr": 3}), columns=names)
    old = ~(free["hr__since"] <= 3)
    assert held.loc[old, ["hr__last", "hr__since"]].isna().all().all()
    pd.testing.assert_frame_equal(held[~old], free[~old])
    others = [n for n in names if n not in ("hr__last", "hr__since")]
    pd.testing.assert_frame_equal(held[others], free[others])
    assert old.any() and (~old).any()


def test_missing_hours_are_refused():
    h = toy(1)
    with pytest.raises(ValueError):
        build_features(h.drop(index=10), keys_of(h), ["hr"], S)


def test_static_encoder_uses_training_categories_only():
    tr = pd.DataFrame({"stay_id": [1, 2], "age": [50.0, 60.0], "unit": ["A", "B"]})
    enc = StaticEncoder().fit(tr)
    assert enc.names == ["age", "unit=A", "unit=B"]
    new = pd.DataFrame({"stay_id": [9], "age": [70.0], "unit": ["C"]})
    assert enc.transform(new, [9, 9]).tolist() == [[70, 0, 0], [70, 0, 0]]


def test_metrics_match_sklearn_and_bootstrap_resamples_patients():
    rng = np.random.default_rng(0)
    p = np.round(rng.random(3000), 2)  # ties
    y = (rng.random(3000) < p * 0.3).astype(float)
    m = point_metrics(y, p)
    assert m["auroc"] == pytest.approx(roc_auc_score(y, p))
    assert m["auprc"] == pytest.approx(average_precision_score(y, p))
    assert m["brier"] == pytest.approx(brier_score_loss(y, p))
    many = evaluate(y, p, np.arange(3000), 200)
    few = evaluate(y, p, np.arange(3000) // 300, 200)
    assert many["auroc_lo"] < m["auroc"] < many["auroc_hi"]
    assert few["patients"] == 10 and evaluate(y, p, np.arange(3000), 200) == many
    none = evaluate(np.zeros(50), p[:50], np.arange(50), 20)
    assert np.isnan(none["auroc"]) and np.isnan(none["auroc_lo"])


def test_bootstrap_weights_equal_repeating_patients():
    from src.evaluation.metrics import _Ranked
    rng = np.random.default_rng(1)
    y, p = (rng.random(40) < 0.4).astype(float), np.round(rng.random(40), 1)
    w = rng.integers(0, 4, 40)
    a, b = _Ranked(y, p)(w), point_metrics(np.repeat(y, w), np.repeat(p, w))
    assert all(a[k] == pytest.approx(b[k]) for k in a)


# end to end
def write_dataset(path, n=120, seed=0):
    """Invented stays where a falling blood pressure raises the risk."""
    rng = np.random.default_rng(seed)
    cfg = load_data_config()
    path.mkdir()
    H, L, ST, SP = [], [], [], []
    for s in range(n):
        los = int(rng.integers(15, 50))
        sick = rng.random() < 0.5
        hours = np.arange(-3, los)
        bp = 85 - (np.clip(hours, 0, None) if sick else 0) + rng.normal(0, 4, len(hours))
        d = pd.DataFrame(np.nan, index=range(len(hours)), columns=cfg.dynamic_variables)
        d.insert(0, "hour", hours)
        d.insert(0, "stay_id", s)
        d["map"] = np.where(rng.random(len(hours)) < 0.7, bp, np.nan)
        H.append(d)
        t = np.arange(4, los)
        y = (sick & (t > 15) & (rng.random(len(t)) < 0.6)).astype(float)
        L.append(pd.DataFrame({"stay_id": s, "pred_hour": t, **{c: y for c in cfg.label_columns}}))
        ST.append({"stay_id": s, **{c: 1.0 for c in cfg.static_variables},
                   "admission_type": "X", "admission_location": "Y", "first_careunit": "MICU"})
        SP.append({"stay_id": s, "subject_id": s // 2,
                   "split": ["train", "train", "train", "val", "test"][s // 2 % 5]})
    for name, df in {"hourly": pd.concat(H), "labels": pd.concat(L), "static": pd.DataFrame(ST),
                     "split": pd.DataFrame(SP)}.items():
        df.to_parquet(path / f"{name}.parquet", index=False)
    (path / "data_config.yaml").write_text(yaml.safe_dump(cfg.raw))
    return path


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    return write_dataset(tmp_path_factory.mktemp("d") / "data")


def small():
    m = copy.deepcopy(MCFG)
    m["models"]["lightgbm"].update(n_estimators=50)
    m["models"]["ebm"].update(max_rounds=50, outer_bags=2, n_jobs=1)
    m["evaluation"]["n_bootstrap"] = 20
    return m


def test_all_models_learn_and_save_a_reusable_bundle(data, tmp_path):
    import joblib
    ds = Dataset(data)
    res = run(ds, small(), tmp_path, ["lr", "lightgbm", "ebm"], ["vaso_4h"], True)
    assert len(res) == 6 and (res["auroc"] > 0.8).all()
    rows = ds.rows("vaso_4h", "test")
    for name in ("lr", "lightgbm", "ebm"):
        b = joblib.load(tmp_path / "vaso_4h" / name / "bundle.joblib")
        p = b["model"].predict(b["featurizer"](ds.hourly, ds.static, rows))
        saved = pd.read_parquet(tmp_path / "vaso_4h" / name / "predictions_test.parquet")["p"]
        assert np.allclose(p, saved)
        blank = ds.hourly.assign(map=np.nan)  # a variable missing entirely must not crash
        assert np.isfinite(b["model"].predict(b["featurizer"](blank, ds.static, rows))).all()


def test_default_run_never_scores_test_patients(data, tmp_path):
    res = run(Dataset(data), small(), tmp_path, ["lr"], ["vaso_4h"], False)
    assert set(res["split"]) == {"val"} and not list(tmp_path.rglob("*test*"))


def test_preprocessing_ignores_validation_and_test_patients(data):
    """Changing val/test patients' data leaves what is learned from training untouched."""
    ds = Dataset(data)
    from src.models.summary_models import make_model
    feat = Featurizer(ds, MCFG["features"], 50)
    tr = ds.rows("vaso_4h", "train")
    other = ~ds.hourly["stay_id"].isin(tr["stay_id"])
    changed = ds.hourly.copy()
    changed.loc[other, "map"] = 500.0
    assert np.array_equal(feat(ds.hourly, ds.static, tr), feat(changed, ds.static, tr), equal_nan=True)
    X = feat(ds.hourly, ds.static, tr)
    fits = [make_model("lr", {"C": [0.01]}).fit(X, tr["y"].to_numpy(), v, np.r_[1.0, np.zeros(9)], None,
                                             feat.names) for v in (X[:10], X[:10] * 50)]
    assert np.array_equal(fits[0].mean, fits[1].mean)
    assert np.array_equal(fits[0].model.coef_, fits[1].model.coef_)


def test_leakage_check_and_row_cap(data):
    ds = Dataset(data)
    feat = Featurizer(ds, MCFG["features"], 50)
    assert future_blanked(ds, feat) == 0
    ds.labels["pred_hour"] -= 1  # make the features look 1 h ahead: the check must fail
    leaky = Featurizer(ds, MCFG["features"], 50)

    class Peek:
        def __call__(self, h, st, rows):
            return leaky(h, st, rows.assign(pred_hour=rows["pred_hour"] + 1))
    assert future_blanked(ds, Peek()) > 0
    d = ds.rows("vaso_4h", "train")
    c = cap_rows(d, 500, 0)
    assert len(c) == 500 and abs(c["y"].mean() - d["y"].mean()) < 0.08
    assert cap_rows(d, None, 0) is d


def test_dataset_refuses_a_patient_in_two_splits(data, tmp_path):
    import shutil
    p = tmp_path / "bad"
    shutil.copytree(data, p)
    sp = pd.read_parquet(p / "split.parquet")
    sp.loc[0, "split"] = "test"
    sp.to_parquet(p / "split.parquet")
    with pytest.raises(ValueError):
        Dataset(p)


def test_stay_weights_give_every_stay_the_same_total():
    from src.models.train import row_weights
    sid = pd.Series([1] * 90 + [2] * 10)
    w = row_weights(sid, "stay")
    assert w.mean() == pytest.approx(1)
    assert w[:90].sum() == pytest.approx(w[90:].sum())
    assert (row_weights(sid, "none") == 1).all()


def test_weighted_metrics_equal_repeating_rows():
    rng = np.random.default_rng(2)
    y, p = (rng.random(60) < 0.3).astype(float), rng.random(60)
    w = rng.integers(1, 4, 60).astype(float)
    r = evaluate(y, p, np.arange(60), 0, weight=w)
    ref = point_metrics(np.repeat(y, w.astype(int)), np.repeat(p, w.astype(int)))
    assert all(r[k] == pytest.approx(ref[k]) for k in ref)
    assert r["auroc_unweighted"] == pytest.approx(point_metrics(y, p)["auroc"])


def test_compare_runs_is_paired_and_zero_against_itself(data, tmp_path):
    from src.evaluation.compare import compare_runs
    m = small()
    run(Dataset(data), m, tmp_path / "a", ["lr"], ["vaso_4h"], with_test=False)
    res = compare_runs(tmp_path / "a", tmp_path / "a", n_bootstrap=20)
    assert len(res) == 1 and res.loc[0, "auroc_diff"] == 0
    assert res.loc[0, "auroc_diff_lo"] == 0 == res.loc[0, "auroc_diff_hi"]
    metrics = pd.read_csv(tmp_path / "a" / "metrics.csv")
    assert (metrics["weighting"] == "none").all() and "auroc_unweighted" not in metrics
