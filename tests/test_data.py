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


def base_cfg() -> DataConfig:
    """Default config, but keeping stays already on vasopressors: the invented stay 200
    (vasopressor from hour 1) is used by many extraction tests."""
    raw = copy.deepcopy(load_data_config().raw)
    raw["cohort"]["exclude_vaso_before_hour"] = None
    return DataConfig(raw)


def cfg_with(**changes) -> DataConfig:
    raw = copy.deepcopy(base_cfg().raw)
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
    cfg = base_cfg()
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
    # history starts at hospital arrival: ED 12.5 h before ICU (-> 13 whole hours), admission 2 h
    assert hourly.groupby("stay_id").hour.min().to_dict() == {100: -13, 200: -2}
    assert hourly.groupby("stay_id").hour.max().to_dict() == {100: 29, 200: 9}


def test_future_data_cannot_change_the_past(tmp_path):
    """Adding data after hour 6 (incl. a lab DRAWN at 2:00 but stored at 6:30)
    must leave every bin before hour 6 unchanged."""
    cfg = base_cfg()
    a = build(write_fake_mimic(tmp_path / "a"), cfg)[1]
    b = build(write_fake_mimic(tmp_path / "b",
                               extra_chart=[(100, h(T0, 6.2), 220045, 140)],
                               extra_lab=[(1, h(T0, 2.0), h(T0, 6.5), 50813, 9.0)]), cfg)[1]
    past_a, past_b = a[a.hour < 6], b[b.hour < 6]
    pd.testing.assert_frame_equal(past_a.reset_index(drop=True), past_b.reset_index(drop=True))
    assert not a.equals(b)


# ---------------------------------------------------------------- labels
def test_fixed_history_window(mimic):
    cfg = cfg_with(timing__history_start=24)
    stays, hourly, _ = build(mimic, cfg)
    assert hourly.hour.min() == -24 and cell(hourly, 100, -5, "creatinine") == pytest.approx(1.1)


def test_no_data_before_hospital_arrival(tmp_path):
    """A lab from 20 h before ICU (before the ED visit at -12.5 h) is not used."""
    root = write_fake_mimic(tmp_path / "m", extra_lab=[(1, h(T0, -21), h(T0, -20), 50813, 4.0)])
    _, hourly, _ = build(root, base_cfg())
    assert hourly[hourly.stay_id == 100].lactate.notna().sum() == 1  # only the in-ICU result


def test_labels(mimic):
    _, _, lab = build(mimic, base_cfg())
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
    cfg = base_cfg()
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


def treat_cfg():
    return base_cfg().with_groups(enable=["treatments"])


def test_time_basis_entered_vs_happened(tmp_path):
    """A heart rate dated 2:10 but typed in at 3:40, a lactate drawn 1:00 / stored 4:30,
    and a height entered at hour 6 (after the first prediction at hour 4)."""
    root = write_fake_mimic(tmp_path / "m")
    ce = pd.read_csv(root / "icu/chartevents.csv.gz")
    late = pd.DataFrame([{**ce.iloc[0].to_dict(), "charttime": str(h(T0, 2.17)),
                          "storetime": str(h(T0, 3.67)), "itemid": 220179, "valuenum": 111.0}])
    ce["storetime"] = ce["storetime"].astype(object)
    ce.loc[ce.itemid == 226730, "storetime"] = str(h(T0, 6.0))
    pd.concat([ce, late]).to_csv(root / "icu/chartevents.csv.gz", index=False)

    entered = base_cfg()
    happened = cfg_with(timing__time_basis="happened")
    s_e, h_e, _ = build(root, entered)
    s_h, h_h, _ = build(root, happened)
    assert cell(h_e, 100, 3, "sbp") == 111 and np.isnan(cell(h_e, 100, 2, "sbp"))
    assert cell(h_h, 100, 2, "sbp") == 111
    assert cell(h_e, 100, 4, "lactate") == 2.0 and cell(h_h, 100, 1, "lactate") == 2.0
    assert np.isnan(s_e.set_index("stay_id").loc[100, "height"])          # entered too late
    assert s_h.set_index("stay_id").loc[100, "height"] == 170


def test_gcs_with_breathing_tube(tmp_path):
    """Verbal 'No Response-ETT' (charted as 1): GCS = eye + motor, flag = 1."""
    root = write_fake_mimic(tmp_path / "m", extra_chart=[
        (100, h(T0, 5.2), 220739, 3), (100, h(T0, 5.2), 223901, 5)],
        extra_text=[(100, h(T0, 5.2), 223900, "No Response-ETT")])
    ce = pd.read_csv(root / "icu/chartevents.csv.gz")
    ce.loc[ce.value == "No Response-ETT", "valuenum"] = 1  # as in MIMIC
    ce.to_csv(root / "icu/chartevents.csv.gz", index=False)
    _, hourly, _ = build(root, base_cfg())
    assert cell(hourly, 100, 5, "gcs") == 8 and cell(hourly, 100, 5, "gcs_verbal_unscorable") == 1
    assert cell(hourly, 100, 3, "gcs") == 15 and cell(hourly, 100, 3, "gcs_verbal_unscorable") == 0
    assert np.isnan(cell(hourly, 100, 7, "gcs_verbal_unscorable"))        # no verbal charted


def test_missing_end_time_does_not_crash(tmp_path):
    root = write_fake_mimic(tmp_path / "m", extra_input=[
        (100, 222168, h(T0, 9.2), None, None, 5.0, "mg", "FinishedRunning")])
    _, hourly, _ = build(root, base_cfg().with_groups(enable=["treatments"]))
    assert cell(hourly, 100, 9, "sedation") == 1


def test_new_measurements(mimic):
    """Urine output (sum, irrigant subtracted, chest tube excluded), merged potassium, statics."""
    stays, hourly, _ = build(mimic, base_cfg())
    assert cell(hourly, 100, 1, "urine_output") == 100
    assert cell(hourly, 100, 2, "urine_output") == 150
    assert np.isnan(cell(hourly, 100, 3, "urine_output"))   # only a chest tube that hour
    assert cell(hourly, 100, 8, "potassium") == pytest.approx(4.2)
    s = stays.set_index("stay_id")
    assert s.loc[100, "height"] == 170 and s.loc[100, "admission_weight"] == 72
    assert s.loc[100, "admission_type"] == "EW EMER." and np.isnan(s.loc[200, "height"])


def test_optional_groups_defaults(mimic):
    assert base_cfg().enabled_groups == ["treatments"]                   # outcome_related off by default
    cfg = base_cfg().with_groups(enable=["outcome_related"])
    _, hourly, _ = build(mimic, cfg)
    s = hourly[hourly.stay_id == 100].set_index("hour")
    no_treat = build(mimic, cfg.with_groups(disable=["treatments"]))[1]
    for treat in ["sedation", "fluids_in", "ventilated", "fio2"]:
        assert treat in hourly and treat not in no_treat
    assert list(s.inotropes.loc[11:15]) == [0, 1, 1, 1, 0]                # dobutamine 12 -> 14.5 h
    # arterial line from arterial BP readings at 1.3 h, 2.3 h, 9.3 h (hold 4 h)
    assert list(s.arterial_line.loc[0:14]) == [0, 1, 1, 1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 0, 0]
    # code status: unknown until charted, full code = 0, DNR/DNI = 1 (text mapped)
    assert np.isnan(s.code_status.loc[-1]) and s.code_status.loc[0] == 0 and s.code_status.loc[15] == 1
    assert cell(hourly, 200, 6, "code_status") == 2                       # comfort measures only
    off = cfg.with_groups(disable=["outcome_related"])
    assert "code_status" not in build(mimic, off)[1]


def test_treatments_group(mimic):
    cfg = treat_cfg()
    _, hourly, _ = build(mimic, cfg)
    s = hourly[hourly.stay_id == 100].set_index("hour")
    # ventilated from ventilator-mode entries at 2.4 h and 6.4 h (hold 6 h); 'Standby' ignored
    assert s.ventilated.loc[1] == 0 and s.ventilated.loc[2:11].eq(1).all() and s.ventilated.loc[12] == 0
    assert s.ventilated.loc[20:].eq(0).all()
    assert s.fio2.loc[2] == pytest.approx(40)                            # 0.4 -> 40 %
    # fluids in: saline 500 mL counted when it ended (3.9 h); the vasopressor's 50 mL never counts
    assert s.fluids_in.loc[3] == 500 and s.fluids_in.loc[0:29].sum() == 500
    # balance = fluids in - all outputs (incl. chest tube)
    assert s.fluid_balance.loc[1] == -100 and s.fluid_balance.loc[3] == 500 - 30
    assert np.isnan(s.sedation.loc[-1])                                   # unknown before ICU
    from src.corruption.corruptions import random_missing
    assert "fluids_in" not in random_missing(hourly, 0.5, cfg=cfg).mask.columns


def test_treatments_cannot_leak_the_future(tmp_path):
    """Records ending, starting or CHARTED after hour 6 must not change anything before hour 6
    (incl. a bolus started at 2:00 but charted at 6:30, and a late ventilator entry)."""
    cfg = treat_cfg()
    a = build(write_fake_mimic(tmp_path / "a"), cfg)[1]
    b = build(write_fake_mimic(tmp_path / "b", extra_input=[
        (100, 225158, h(T0, 2.0), h(T0, 2.5), h(T0, 6.5), 250.0, "ml", "FinishedRunning"),
        (100, 222168, h(T0, 6.1), h(T0, 8.0), None, 10.0, "mg", "FinishedRunning"),
        (100, 225158, h(T0, 5.0), h(T0, 7.0), None, 1000.0, "ml", "FinishedRunning"),
    ], extra_text=[(100, h(T0, 6.2), 223758, "Comfort measures only")],
       extra_output=[(100, h(T0, 6.5), 226559, 80)],
       extra_chart=[(100, h(T0, 6.6), 220050, 140)]), cfg)[1]
    pd.testing.assert_frame_equal(a[a.hour < 6].reset_index(drop=True),
                                  b[b.hour < 6].reset_index(drop=True))
    assert cell(b, 100, 6, "fluids_in") == 250 and cell(b, 100, 7, "fluids_in") == 1000


def test_known_from_start_vs_charted(tmp_path):
    """A record charted at its END: hidden until charted under the strict rule,
    visible from its start with known_from=start."""
    root = write_fake_mimic(tmp_path / "m", extra_procedure=[
        (100, 225802, h(T0, 2.5), h(T0, 5.2), h(T0, 5.5))])  # dialysis charted after it ended

    def with_known_from(value):
        raw = copy.deepcopy(treat_cfg().raw)
        raw["optional_groups"]["treatments"]["variables"]["dialysis"]["known_from"] = value
        return DataConfig(raw)
    strict = build(root, with_known_from("charted"))[1]
    assert strict[strict.stay_id == 100].set_index("hour").dialysis.loc[2:4].sum() == 0
    loose = build(root, with_known_from("start"))[1]
    assert list(loose[loose.stay_id == 100].set_index("hour").dialysis.loc[2:5]) == [1, 1, 1, 1]


def test_outcome_drugs_can_never_be_inputs():
    raw = copy.deepcopy(base_cfg().raw)
    raw["optional_groups"]["treatments"]["variables"]["vaso_dose"] = {
        "source": "input", "kind": "active", "itemids": [221906]}
    with pytest.raises(ValueError, match="leak"):
        DataConfig(raw).check()
    with pytest.raises(KeyError):
        base_cfg().with_groups(enable=["no_such_group"])


def test_stratified_split_balances_events():
    rng = np.random.default_rng(0)
    stays = pd.DataFrame({"stay_id": range(400), "subject_id": np.arange(400) // 2,
                          "vaso_event_hour": np.where(rng.random(400) < 0.1, 5.0, np.nan),
                          "mortality_event_hour": np.nan})
    fr = {"train": 0.7, "val": 0.15, "test": 0.15}
    sp = make_split(stays, fr, seed=1, stratify="any_event")
    assert (sp.groupby("subject_id").split.nunique() == 1).all()       # still patient-level
    ev = stays.vaso_event_hour.notna().groupby(stays.subject_id).any()
    by_group = ev.groupby(sp.drop_duplicates("subject_id").set_index("subject_id").split).mean()
    assert by_group.max() - by_group.min() < 0.03                       # similar event share
    assert make_split(stays, fr, seed=1).split.notna().all()           # default still random
    with pytest.raises(ValueError):
        make_split(stays, fr, stratify="bogus")


def test_new_outcome_is_one_config_entry(mimic):
    raw = copy.deepcopy(base_cfg().raw)
    raw["outcomes"]["phenylephrine"] = {"event": "first_input", "itemids": [221749], "horizons": [6]}
    cfg = DataConfig(raw)
    _, _, lab = build(mimic, cfg)
    assert "phenylephrine_6h" in lab.columns and cfg.label_columns[-1] == "phenylephrine_6h"


def test_patient_sample_gives_the_same_rows_as_the_full_build(mimic):
    cfg = base_cfg()
    _, full, _ = build(mimic, cfg)
    stays = load_stays(mimic, cfg, sample_patients=1, seed=0)
    assert stays["subject_id"].nunique() == 1
    part = build_hourly(mimic, apply_cohort(stays, cfg)[0], cfg)
    want = full[full["stay_id"].isin(stays["stay_id"])].reset_index(drop=True)
    pd.testing.assert_frame_equal(part, want)
    assert len(load_stays(mimic, cfg, sample_patients=99)) == 2


# ------------------------------------------------------------- full-data build
def test_batched_build_equals_direct_build_and_cache_is_reused(mimic, tmp_path, capsys):
    from src.data.build_dataset import build as build_all
    cfg = base_cfg()
    stays, hourly, labels = build(mimic, cfg)
    for n, batch in enumerate([1, 2, 50]):
        out = tmp_path / f"o{n}"
        build_all(mimic, out, cfg, batch_stays=batch)
        pd.testing.assert_frame_equal(pd.read_parquet(out / "hourly.parquet"), hourly)
        pd.testing.assert_frame_equal(pd.read_parquet(out / "labels.parquet"), labels)
        pd.testing.assert_frame_equal(pd.read_parquet(out / "stays.parquet"), stays, check_dtype=False)
        assert not (out / "_events").exists() and not list(out.glob("*.tmp"))
    cache = tmp_path / "cache"
    build_all(mimic, tmp_path / "a", cfg, cache=cache)
    capsys.readouterr()
    no_treat = cfg.with_groups(disable=["treatments"])
    build_all(mimic, tmp_path / "b", no_treat, cache=cache)      # other variant, same cache
    assert "reused" in capsys.readouterr().out
    direct = build(mimic, no_treat)[1]
    pd.testing.assert_frame_equal(pd.read_parquet(tmp_path / "b/hourly.parquet"), direct)
    build_all(mimic, tmp_path / "c", cfg, cache=cache, sample_patients=1)  # other stays: rebuilt
    assert "reused" not in capsys.readouterr().out


def test_labs_reach_every_stay_of_a_patient_across_batches(mimic, tmp_path):
    from src.data.partition import partition
    stays = load_stays(mimic, base_cfg()).assign(subject_id=1)
    dirs = partition(mimic, stays, base_cfg(), tmp_path / "c", 1, log=lambda m: None)
    n = [len(pd.read_parquet(d / "hosp/labevents.parquet")) for d in dirs]
    assert len(n) == 2 and n[0] == n[1] > 0


def test_truncated_file_is_detected_and_never_looks_finished(mimic, tmp_path):
    from src.data.build_dataset import build as build_all
    from src.data.check_raw import check_files
    import hashlib
    f = mimic / "hosp/labevents.csv.gz"
    lines = [f"{hashlib.sha256(p.read_bytes()).hexdigest()} {p.relative_to(mimic)}"
             for p in mimic.rglob("*.gz")]
    pd.DataFrame({"itemid": [1], "label": ["x"]}).to_csv(mimic / "hosp/d_labitems.csv.gz")
    f.write_bytes(f.read_bytes()[:-40])
    (mimic / "SHA256SUMS.txt").write_text("\n".join(lines))
    assert any("labevents" in p and "incomplete" in p for p in check_files(mimic))
    with pytest.raises(Exception):
        build_all(mimic, tmp_path / "o", base_cfg())
    assert not (tmp_path / "o/hourly.parquet").exists()


def test_cache_never_deletes_a_folder_it_did_not_make(mimic, tmp_path):
    from src.data.partition import partition
    (tmp_path / "mine").mkdir()
    (tmp_path / "mine/keep.txt").write_text("x")
    cfg = base_cfg()
    with pytest.raises(ValueError):
        partition(mimic, load_stays(mimic, cfg), cfg, tmp_path / "mine", 2)
    assert (tmp_path / "mine/keep.txt").exists()


def test_crash_report_hides_data_values():
    from src.run_all import safe_error
    try:
        raise ValueError("stay 12345 has heart rate 87")
    except ValueError as e:
        msg = safe_error(e)
    assert "12345" not in msg and "ValueError" in msg and "test_data.py" in msg


def test_stay_without_end_time_is_left_out(mimic, tmp_path):
    from src.data.build_dataset import build as build_all
    p = mimic / "icu/icustays.csv.gz"
    s = pd.read_csv(p)
    s.loc[1, "outtime"] = None
    s.to_csv(p, index=False)
    build_all(mimic, tmp_path / "o", base_cfg())
    assert pd.read_parquet(tmp_path / "o/stays.parquet")["stay_id"].tolist() == [100]


# ---------------------------------------------------------------- decisions of 2026-11-25
def test_default_drops_stays_already_on_vasopressors(mimic):
    cfg = load_data_config()
    stays, counts = apply_cohort(load_stays(mimic, cfg), cfg)
    assert list(stays.stay_id) == [100]  # stay 200: vasopressor from hour 1
    assert counts[-1] == ("on vasopressors at admission", 1)


def test_death_counts_only_shortly_after_icu_discharge():
    from src.data.events import death
    out = pd.Timestamp("2150-01-02")
    stays = pd.DataFrame({"intime": out - pd.Timedelta(hours=20), "outtime": out,
                          "deathtime": [out - pd.Timedelta(hours=5), out + pd.Timedelta(hours=10),
                                        out + pd.Timedelta(hours=30), pd.NaT]})
    got = death(None, stays, max_hours_after_discharge=24)
    assert got.iloc[0] == 15 and got.iloc[1] == 30 and np.isnan(got.iloc[2]) and np.isnan(got.iloc[3])
    assert death(None, stays).iloc[2] == 50  # null = any in-hospital death
