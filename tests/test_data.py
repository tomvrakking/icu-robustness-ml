"""Data pipeline tests on the invented 2-patient MIMIC folder."""
import copy

import numpy as np
import pandas as pd
import pytest

from src.config import DataConfig, load_data_config
from src.data.extract import apply_cohort, build_hourly, load_stays
from src.data.labels import build_labels
from src.data.split import make_split

from .fake_mimic import T0, h, write_fake_mimic


def cfg_with(**changes) -> DataConfig:
    raw = copy.deepcopy(load_data_config().raw)
    for path, value in changes.items():
        section, key = path.split("__")
        raw[section][key] = value
    return DataConfig(raw)


@pytest.fixture
def mimic(tmp_path):
    return write_fake_mimic(tmp_path / "mimic")


def build(mimic_dir, cfg):
    stays, _ = apply_cohort(load_stays(mimic_dir, cfg), cfg)
    return stays, build_hourly(mimic_dir, stays, cfg), build_labels(stays, cfg)


def cell(hourly, stay, hour, var):
    return hourly.set_index(["stay_id", "hour"]).loc[(stay, hour), var]


# ---------------------------------------------------------------- hourly table
def test_hourly_binning_cleaning_and_lab_timing(mimic):
    cfg = load_data_config()
    stays, hourly, _ = build(mimic, cfg)
    assert list(hourly.columns[2:]) == cfg.dynamic_variables
    assert cell(hourly, 100, 0, "heart_rate") == pytest.approx(85)       # mean in hour
    assert np.isnan(cell(hourly, 100, 1, "heart_rate"))                  # 999 dropped
    assert cell(hourly, 100, 2, "heart_rate") == 100                     # 2:00 -> bin 2
    assert cell(hourly, 100, 1, "temperature") == pytest.approx(37, abs=0.01)
    assert cell(hourly, 100, 3, "gcs") == 15 and np.isnan(cell(hourly, 100, 4, "gcs"))
    # lab placed when the RESULT was available (4:30), not when drawn (1:00)
    assert np.isnan(cell(hourly, 100, 1, "lactate")) and cell(hourly, 100, 4, "lactate") == 2.0
    assert cell(hourly, 100, -5, "creatinine") == pytest.approx(1.1)
    assert hourly.hour.min() == -cfg.timing["pre_icu_hours"]
    assert hourly.groupby("stay_id").hour.max().to_dict() == {100: 29, 200: 9}


def test_future_data_cannot_change_the_past(tmp_path):
    """Adding data after hour 6 (incl. a lab DRAWN at 2:00 but stored at 6:30)
    must leave every bin before hour 6 unchanged."""
    cfg = load_data_config()
    a = build(write_fake_mimic(tmp_path / "a"), cfg)[1]
    b = build(write_fake_mimic(tmp_path / "b",
                               extra_chart=[(100, h(T0, 6.2), 220045, 140)],
                               extra_lab=[(1, h(T0, 2.0), h(T0, 6.5), 50813, 9.0)]), cfg)[1]
    past_a, past_b = a[a.hour < 6], b[b.hour < 6]
    pd.testing.assert_frame_equal(past_a.reset_index(drop=True), past_b.reset_index(drop=True))
    assert not a.equals(b)


# ---------------------------------------------------------------- labels
def test_labels(mimic):
    _, _, lab = build(mimic, load_data_config())
    lab = lab.set_index(["stay_id", "pred_hour"])
    assert lab.loc[100].index.min() == 4 and lab.loc[100].index.max() == 29
    # vasopressor at 7.5 h (the 'Rewritten' row at 5 h is ignored)
    assert lab.loc[(100, 4), "vaso_4h"] == 1 and lab.loc[(100, 3 + 4), "vaso_4h"] == 1
    assert np.isnan(lab.loc[(100, 8), "vaso_4h"])
    # stay 200: on vasopressors from hour 1 -> never at risk; dies at 9 h
    assert lab.loc[200, "vaso_4h"].isna().all()
    assert (lab.loc[200].loc[4:8, "mortality_24h"] == 1).all()
    assert np.isnan(lab.loc[(200, 9), "mortality_24h"])


def test_label_rows_only_look_forward(mimic):
    cfg = load_data_config()
    stays, _, lab = build(mimic, cfg)
    ev = lab.merge(stays[["stay_id", "vaso_event_hour"]], on="stay_id")
    pos = ev[ev.vaso_4h == 1]
    assert ((pos.vaso_event_hour > pos.pred_hour) & (pos.vaso_event_hour <= pos.pred_hour + 4)).all()


def test_max_prediction_hour(mimic):
    _, _, lab = build(mimic, cfg_with(timing__max_prediction_hour=12))
    assert lab.pred_hour.max() == 12


# ---------------------------------------------------------------- cohort / split
def test_cohort_options(mimic):
    cfg = cfg_with(cohort__exclude_vaso_before_hour=4)
    stays, counts = apply_cohort(load_stays(mimic, cfg), cfg)
    assert list(stays.stay_id) == [100] and counts[-1] == ("on vasopressors at admission", 1)
    cfg = cfg_with(cohort__exclude_first_careunits=["Cardiac Vascular Intensive Care Unit (CVICU)"])
    assert list(apply_cohort(load_stays(mimic, cfg), cfg)[0].stay_id) == [100]


def test_split_is_patient_level_and_deterministic():
    stays = pd.DataFrame({"stay_id": range(300), "subject_id": np.arange(300) // 2})
    fr = {"train": 0.7, "val": 0.15, "test": 0.15}
    s1, s2 = make_split(stays, fr, seed=3), make_split(stays.sample(frac=1, random_state=0), fr, seed=3)
    assert (s1.groupby("subject_id").split.nunique() == 1).all()
    assert s1.set_index("stay_id").split.equals(s2.set_index("stay_id").split.sort_index())
    n = s1.drop_duplicates("subject_id").split.value_counts()
    assert n["train"] == 105 and {n["val"], n["test"]} == {22, 23}


def test_treatments_off_by_default_and_work_when_enabled(mimic):
    cfg = load_data_config()
    assert cfg.treatments == []
    raw = copy.deepcopy(cfg.raw)
    raw["treatment_variables"] = {
        "ventilation": {"table": "procedureevents", "itemids": [225792, 225794], "kind": "active"},
        "fluids_ml": {"table": "inputevents", "itemids": [225158], "kind": "amount"},
    }
    cfg = DataConfig(raw)
    _, hourly, _ = build(mimic, cfg)
    s = hourly[hourly.stay_id == 100].set_index("hour")
    assert list(s.ventilation.loc[1:6]) == [0, 1, 1, 1, 1, 0]           # running 2.5 h -> 5.2 h
    assert s.fluids_ml.loc[3] == 500 and s.fluids_ml.loc[0:29].sum() == 500
    assert np.isnan(s.ventilation.loc[-1])                              # unknown before ICU
    assert (hourly[(hourly.stay_id == 200) & (hourly.hour >= 0)][["ventilation", "fluids_ml"]] == 0).all().all()
    # treatments are not corrupted by default
    from src.corruption.corruptions import random_missing
    assert "ventilation" not in random_missing(hourly, 0.5, cfg=cfg).mask.columns


def test_new_outcome_is_one_config_entry(mimic):
    raw = copy.deepcopy(load_data_config().raw)
    raw["outcomes"]["phenylephrine"] = {"event": "first_input", "itemids": [221749], "horizons": [6]}
    cfg = DataConfig(raw)
    _, _, lab = build(mimic, cfg)
    assert "phenylephrine_6h" in lab.columns and cfg.label_columns[-1] == "phenylephrine_6h"
