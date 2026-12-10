"""Robustness evaluation on saved models, imputation variants. Invented data only."""
import numpy as np
import pandas as pd
import pytest

from src.evaluation import robustness
from src.models.imputation import fill_values
from src.models.registry import make_model
from src.data.dataset import Dataset
from src.features.featurizer import Featurizer
from src.models.train import run

from tests.helpers import MCFG, small, write_dataset


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    root = tmp_path_factory.mktemp("rob")
    data = write_dataset(root / "data")
    ds = Dataset(data)
    m = small()
    run(ds, m, root / "res", ["lr", "lightgbm", "ebm"], ["vaso_4h", "mortality_24h"], False)
    run(ds, m, root / "imp", ["lr_median", "lr_normal", "lightgbm_median"], ["vaso_4h"], False)
    return root, data


def test_runs_on_saved_models_and_passes_its_sanity_checks(trained, capsys):
    root, data = trained
    robustness.main(["--data", str(data), "--results", str(root / "res"), str(root / "imp"),
                     "--bootstrap", "10", "--seeds", "2", "--spike-fracs", "0.05", "0.2",
                     "--hist-variable", "map", "--out", str(root / "out")])
    printed = capsys.readouterr().out
    assert "PROBLEM" not in printed and "CHECK" not in printed
    assert printed.count("-> OK") == 3  # level 0, share hit, clean scores = metrics.csv
    res = pd.read_csv(root / "out" / "robustness_val.csv")
    assert set(res.experiment) == {"random_missing", "monitor_gap", "spike_size", "spike_frac"}
    assert set(res.model) == {"lr", "lightgbm", "ebm", "lr_median", "lr_normal", "lightgbm_median"}
    zero = res[(res.level == 0) & (res.rows == "all")]
    assert np.allclose(zero[["auroc_delta", "auprc_delta"]], 0, atol=1e-12)
    assert set(res.loc[res.level > 0, "n_draws"]) == {2}
    chk = pd.read_csv(root / "out" / "checks_val.csv")
    fr = chk[chk.requested_share.notna() & (chk.level != 0)]
    assert (fr.share_hit - fr.requested_share).abs().max() < 0.05  # ~600 values here
    for f in ["robustness_auroc_val.png", "robustness_auprc_val.png",
              "spikes_histogram_val.png", "clean_val.csv"]:
        assert (root / "out" / f).exists()
    # heavy spikes on the only informative variable must hurt
    sp = res[(res.experiment == "spike_frac") & (res.level == 0.2) & (res.rows == "all")]
    assert (sp["auroc_delta"] < 0).any()


def test_max_patients_and_test_split(trained):
    root, data = trained
    robustness.main(["--data", str(data), "--results", str(root / "res"), "--models", "lr",
                     "--experiments", "random_missing", "--max-patients", "5", "--bootstrap", "5",
                     "--out", str(root / "small"), "--tag", "trial"])
    res = pd.read_csv(root / "small" / "robustness_val_trial.csv")
    assert set(res.model) == {"lr"}
    clean = pd.read_csv(root / "small" / "clean_val_trial.csv")
    assert (clean["rows"] < len(Dataset(data).rows("vaso_4h", "val"))).all()


def test_affected_rows_full_history_and_window():
    class R:
        data = pd.DataFrame({"stay_id": 0, "hour": range(8)})
        mask = pd.DataFrame({"x": [False, False, True] + [False] * 5})
    keys = pd.DataFrame({"stay_id": 0, "pred_hour": range(1, 9)})
    # the hit at hour 2 is seen by every prediction from T = 3 on (full history) ...
    assert robustness.affected_rows(R, keys).tolist() == [False, False, True, True, True, True,
                                                          True, True]
    # ... or only by T = 3, 4 with a 2-hour window
    assert robustness.affected_rows(R, keys, window=2).tolist() == [False, False, True, True,
                                                                    False, False, False, False]


def test_flags_are_not_corrupted():
    from src.config import load_data_config
    cfg = load_data_config()
    v = robustness.value_variables(cfg, cfg.dynamic_variables)
    assert "gcs_verbal_unscorable" not in v and "heart_rate" in v
    assert not set(v) & set(cfg.optional)


def test_imputation_variants(trained):
    root, data = trained
    ds = Dataset(data)
    feat = Featurizer(ds, MCFG["features"], 50)
    tr = ds.rows("vaso_4h", "train")
    X, y = feat(ds.hourly, ds.static, tr), tr["y"].to_numpy()
    fit = {imp: make_model("lr", {"C": [0.01], "imputation": imp}).fit(
        X, y, X[:50], y[:50], None, feat.names) for imp in ("median_flags", "median", "normal")}
    assert len(fit["median"].flag_cols) == 0 < len(fit["median_flags"].flag_cols)
    i = feat.names.index("heart_rate__last")  # never measured in the invented data
    assert fit["normal"].fill[i] == 80 and fit["median_flags"].fill[i] == 0
    names = ["map__last", "map__wdelta", "map__since", "map__wcount", "age", "weight__last"]
    f = fill_values(names, "normal")
    assert f[0] == 85 and f[1] == 0 and np.isnan(f[2:]).all()
    lgb = make_model("lightgbm", {**MCFG["models"]["lightgbm"], "n_estimators": 20,
                                  "imputation": "median"}).fit(X, y, X[:200], y[:200], None, feat.names)
    assert np.isfinite(lgb.predict(X)).all() and not np.isnan(lgb.fill).any()
    with pytest.raises(ValueError):
        make_model("lr", {"imputation": "mean"})

def test_empty_panel_says_why(tmp_path):
    import pandas as pd
    from src.evaluation import robustness as R
    from src.visualization.robustness import plot_robustness
    base = {"experiment": "monitor_gap", "task": "vaso_4h", "model": "lr", "n_rows": 10, "n_draws": 1,
            "auroc_delta_lo": 0.0, "auroc_delta_hi": 0.0}
    res = pd.DataFrame([{**base, "level": 0, "rows": "all", "n_events": 2, "auroc_delta": 0.0},
                        {**base, "level": 1, "rows": "affected", "n_events": 0, "auroc_delta": None,
                         "auroc_delta_lo": None, "auroc_delta_hi": None}])
    import matplotlib.axes
    texts = []
    orig = matplotlib.axes.Axes.text
    matplotlib.axes.Axes.text = lambda self, *a, **k: texts.append(a[2]) or orig(self, *a, **k)
    try:
        plot_robustness(res, "auroc", {"monitor_gap": R.EXPERIMENTS["monitor_gap"]},
                        tmp_path / "f.png")
    finally:
        matplotlib.axes.Axes.text = orig
    assert "no event among the affected predictions" in texts


def test_clinical_scenarios_with_plausibility_filter(trained, capsys):
    root, data = trained
    # admission clock times so that the night scenario can run
    ds = Dataset(data)
    stays = ds.split[["stay_id"]].copy()
    stays["intime"] = pd.Timestamp("2150-01-01 20:00") + pd.to_timedelta(stays["stay_id"] % 24,
                                                                         unit="h")
    stays.to_parquet(data / "stays.parquet", index=False)
    robustness.main(["--data", str(data), "--results", str(root / "res"), "--models", "lr",
                     "lightgbm", "--experiments", "clinical", "spike_size", "--filter",
                     "--bootstrap", "5", "--hist-variable", "map", "--out", str(root / "clin")])
    printed = capsys.readouterr().out
    assert "PROBLEM" not in printed and printed.count("-> OK") >= 2
    assert "SANITY plausibility filter on clean data: 0 values removed -> OK" in printed
    res = pd.read_csv(root / "clin" / "robustness_val.csv")
    assert set(robustness.GROUPS["clinical"]) <= set(res.experiment)
    zero = res[(res.level == 0) & (res.rows == "all")]
    assert np.allclose(zero[["auroc_delta", "auprc_delta"]], 0, atol=1e-12)
    # filtered variants only for scenarios that change values
    filt = res[res.model.str.endswith("+filter")]
    assert set(filt.experiment) == {e for e in res.experiment.unique()
                                    if robustness.EXPERIMENTS[e].get("filterable")}
    chk = pd.read_csv(root / "clin" / "checks_val.csv")
    # spikes push map below 0 / above 250 sometimes: the filter removes them; a 30 mmHg
    # offset on a map around 85 never leaves the range
    assert chk.loc[(chk.experiment == "spike_size") & (chk.level == 10),
                   "removed_by_filter"].iloc[0] > 0
    assert chk.loc[(chk.experiment == "bp_offset") & (chk.level == 30),
                   "removed_by_filter"].iloc[0] == 0
    # one figure page for the basic experiment, two for the nine clinical ones
    pages = sorted(p.name for p in (root / "clin").glob("robustness_auroc_val*.png"))
    assert len(pages) == 3, pages
    summ = pd.read_csv(root / "clin" / "summary_auprc_val.csv", index_col=0)
    assert {"lr", "lightgbm", "lr+filter"} <= set(summ.index)


def test_experiment_groups_and_night_skip(trained, capsys):
    root, data = trained
    assert robustness.resolve_experiments(["basic", "lab_gap", "basic"]) == \
        robustness.GROUPS["basic"] + ["lab_gap"]
    with pytest.raises(SystemExit):
        robustness.resolve_experiments(["nonsense"])
    f = data / "stays.parquet"
    if f.exists():
        f.unlink()
    robustness.main(["--data", str(data), "--results", str(root / "res"), "--models", "lr",
                     "--experiments", "night_sparse", "lab_delay", "--max-patients", "6",
                     "--bootstrap", "3", "--out", str(root / "night")])
    assert "night_sparse skipped" in capsys.readouterr().out
    res = pd.read_csv(root / "night" / "robustness_val.csv")
    assert set(res.experiment) == {"lab_delay"}


def test_filtered_models_are_compared_with_filtered_clean_data(trained, tmp_path, capsys):
    """If clean data had out-of-range values, level 0 must still show no change for +filter."""
    root, data = trained
    import shutil
    d2 = tmp_path / "data_dirty"
    shutil.copytree(data, d2)
    h = pd.read_parquet(d2 / "hourly.parquet")
    h.loc[h.index[::50], "map"] = 999.0          # out of range [0, 250]
    h.to_parquet(d2 / "hourly.parquet", index=False)
    robustness.main(["--data", str(d2), "--results", str(root / "res"), "--models", "lr",
                     "--experiments", "spike_size", "--filter", "--bootstrap", "3",
                     "--out", str(tmp_path / "o")])
    printed = capsys.readouterr().out
    assert "SANITY plausibility filter on clean data" in printed and "CHECK" in printed
    res = pd.read_csv(tmp_path / "o" / "robustness_val.csv")
    zero = res[(res.level == 0) & (res.rows == "all")]
    assert np.allclose(zero[["auroc_delta", "auprc_delta"]], 0, atol=1e-12)
