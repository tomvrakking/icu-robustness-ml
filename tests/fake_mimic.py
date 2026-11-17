"""A tiny invented MIMIC-IV folder (2 patients) for end-to-end tests. No real data."""
from pathlib import Path

import pandas as pd

T0 = pd.Timestamp("2150-01-01 00:00")
T1 = pd.Timestamp("2150-02-01 00:00")


def h(t0, hours):
    return t0 + pd.Timedelta(hours=hours)


def write_fake_mimic(root: Path, extra_chart=(), extra_lab=()) -> Path:
    """Stay 100 (patient 1): 30 h, MICU, vasopressor at 7.5 h, survives.
    Stay 200 (patient 2): 10 h, CVICU, vasopressor at 1 h, dies at 9 h."""
    (root / "icu").mkdir(parents=True, exist_ok=True)
    (root / "hosp").mkdir(parents=True, exist_ok=True)

    pd.DataFrame({
        "subject_id": [1, 2], "hadm_id": [10, 20], "stay_id": [100, 200],
        "first_careunit": ["Medical Intensive Care Unit (MICU)",
                           "Cardiac Vascular Intensive Care Unit (CVICU)"],
        "last_careunit": ["x", "x"], "intime": [T0, T1],
        "outtime": [h(T0, 30), h(T1, 10)], "los": [30 / 24, 10 / 24],
    }).to_csv(root / "icu/icustays.csv.gz", index=False)
    pd.DataFrame({"subject_id": [1, 2], "gender": ["F", "M"], "anchor_age": [60, 70],
                  "anchor_year": [2150, 2150], "anchor_year_group": ["x", "x"],
                  "dod": [None, "2150-02-01"]}).to_csv(root / "hosp/patients.csv.gz", index=False)
    pd.DataFrame({"subject_id": [1, 2], "hadm_id": [10, 20],
                  "deathtime": [None, h(T1, 9)]}).to_csv(root / "hosp/admissions.csv.gz", index=False)

    pd.DataFrame({  # vasopressors (+ a rewritten row to ignore) and one 500 mL saline bolus
        "stay_id": [100, 100, 200, 100], "itemid": [221906, 221906, 221749, 225158],
        "starttime": [h(T0, 7.5), h(T0, 5), h(T1, 1), h(T0, 3.4)],
        "endtime": [h(T0, 9), h(T0, 6), h(T1, 5), h(T0, 3.9)], "amount": [1.0, 1.0, 1.0, 500.0],
        "statusdescription": ["FinishedRunning", "Rewritten", "FinishedRunning", "FinishedRunning"],
    }).to_csv(root / "icu/inputevents.csv.gz", index=False)
    pd.DataFrame({  # invasive ventilation 2.5 h -> 5.2 h
        "stay_id": [100], "itemid": [225792], "starttime": [h(T0, 2.5)], "endtime": [h(T0, 5.2)],
        "value": [162], "statusdescription": ["FinishedRunning"],
    }).to_csv(root / "icu/procedureevents.csv.gz", index=False)

    chart = [  # (stay, time, itemid, value)
        (100, h(T0, 0.5), 220045, 80), (100, h(T0, 0.75), 220045, 90),  # bin 0 -> mean 85
        (100, h(T0, 2.0), 220045, 100),                                    # exactly 2:00 -> bin 2
        (100, h(T0, 1.2), 223761, 98.6),                                   # °F -> 37 °C, bin 1
        (100, h(T0, 1.5), 220045, 999),                                    # implausible -> dropped
        (100, h(T0, -1), 220045, 70),                                      # before ICU -> dropped
        (100, h(T0, 3.2), 220739, 4), (100, h(T0, 3.2), 223900, 5),
        (100, h(T0, 3.2), 223901, 6),                                      # GCS 15 at bin 3
        (100, h(T0, 4.2), 220739, 4),                                      # incomplete GCS -> NaN
        (200, h(T1, 0.5), 220045, 120),
        *extra_chart,
    ]
    pd.DataFrame(chart, columns=["stay_id", "charttime", "itemid", "valuenum"]).assign(
        subject_id=0, hadm_id=0, value="", valueuom="", storetime=None, caregiver_id=0, warning=0,
    ).to_csv(root / "icu/chartevents.csv.gz", index=False)

    labs = [  # (subject, charttime, storetime, itemid, value)
        (1, h(T0, 1.0), h(T0, 4.5), 50813, 2.0),    # lactate drawn 1:00, result 4:30 -> bin 4
        (1, h(T0, -5.5), h(T0, -5), 50912, 1.1),    # creatinine before ICU -> bin -5
        (1, h(T0, -31), h(T0, -30), 50912, 1.0),    # too early -> dropped
        *extra_lab,
    ]
    pd.DataFrame(labs, columns=["subject_id", "charttime", "storetime", "itemid", "valuenum"]).assign(
        labevent_id=0, hadm_id=0, specimen_id=0, value="", valueuom="", flag="", priority="",
        comments="", order_provider_id="", ref_range_lower=0, ref_range_upper=0,
    ).to_csv(root / "hosp/labevents.csv.gz", index=False)
    return root
