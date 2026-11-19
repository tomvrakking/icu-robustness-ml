"""A tiny invented MIMIC-IV folder (2 patients) for end-to-end tests. No real data."""
from pathlib import Path

import pandas as pd

T0 = pd.Timestamp("2150-01-01 00:00")
T1 = pd.Timestamp("2150-02-01 00:00")


def h(t0, hours):
    return t0 + pd.Timedelta(hours=hours)


def write_fake_mimic(root: Path, extra_chart=(), extra_lab=(), extra_input=(), extra_text=(),
                     extra_output=(), extra_procedure=()) -> Path:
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
                  "edregtime": [h(T0, -12.5), None],          # patient 1: ED 12.5 h before ICU
                  "admittime": [h(T0, -10), h(T1, -2)],       # patient 2: admitted 2 h before ICU
                  "deathtime": [None, h(T1, 9)],
                  "admission_type": ["EW EMER.", "SURGICAL SAME DAY ADMISSION"],
                  "admission_location": ["EMERGENCY ROOM", "PHYSICIAN REFERRAL"],
                  }).to_csv(root / "hosp/admissions.csv.gz", index=False)

    inputs = [  # (stay, itemid, start, end, store, amount, unit, status)
        (100, 221906, h(T0, 7.5), h(T0, 9), None, 50.0, "ml", "FinishedRunning"),  # vasopressor (mL!)
        (100, 221906, h(T0, 5), h(T0, 6), None, 1.0, "mg", "Rewritten"),          # ignored
        (200, 221749, h(T1, 1), h(T1, 5), None, 1.0, "mg", "FinishedRunning"),
        (100, 225158, h(T0, 3.4), h(T0, 3.9), None, 500.0, "ml", "FinishedRunning"),  # saline bolus
        (100, 221653, h(T0, 12), h(T0, 14.5), None, 5.0, "mg", "FinishedRunning"),   # dobutamine
        *extra_input,
    ]
    pd.DataFrame(inputs, columns=["stay_id", "itemid", "starttime", "endtime", "storetime",
                                  "amount", "amountuom", "statusdescription"]
                 ).to_csv(root / "icu/inputevents.csv.gz", index=False)
    procs = [  # (stay, itemid, start, end, store)
        (100, 225792, h(T0, 2.5), h(T0, 5.2), None),     # invasive ventilation procedure record
        (100, 225752, h(T0, 1.0), h(T0, 20.0), None),    # arterial line
        *extra_procedure,
    ]
    pd.DataFrame(procs, columns=["stay_id", "itemid", "starttime", "endtime", "storetime"]).assign(
        value=1, statusdescription="FinishedRunning").to_csv(root / "icu/procedureevents.csv.gz",
                                                             index=False)
    outputs = [  # (stay, time, itemid, mL)
        (100, h(T0, 1.2), 226559, 60), (100, h(T0, 1.7), 226559, 40),   # Foley: 100 mL in hour 1
        (100, h(T0, 2.3), 226560, 200), (100, h(T0, 2.5), 227488, 50),  # void 200 - irrigant 50
        (100, h(T0, 3.1), 226588, 30),                                  # chest tube: not urine
        *extra_output,
    ]
    pd.DataFrame(outputs, columns=["stay_id", "charttime", "itemid", "value"]).assign(
        storetime=None, valueuom="ml").to_csv(root / "icu/outputevents.csv.gz", index=False)

    pd.DataFrame({"itemid": [221906, 221749, 225158, 225792, 222168, 221653, 225752],
                  "label": ["Norepinephrine", "Phenylephrine", "NaCl 0.9%", "Invasive Ventilation",
                            "Propofol", "Dobutamine", "Arterial Line"]}
                 ).to_csv(root / "icu/d_items.csv.gz", index=False)

    chart = [  # (stay, time, itemid, numeric value)
        (100, h(T0, 0.5), 220045, 80), (100, h(T0, 0.75), 220045, 90),  # bin 0 -> mean 85
        (100, h(T0, 2.0), 220045, 100),                                    # exactly 2:00 -> bin 2
        (100, h(T0, 1.2), 223761, 98.6),                                   # °F -> 37 °C, bin 1
        (100, h(T0, 1.5), 220045, 999),                                    # implausible -> dropped
        (100, h(T0, -1), 220045, 70),                                      # before ICU -> dropped
        (100, h(T0, 3.2), 220739, 4), (100, h(T0, 3.2), 223900, 5),
        (100, h(T0, 3.2), 223901, 6),                                      # GCS 15 at bin 3
        (100, h(T0, 4.2), 220739, 4),                                      # incomplete GCS -> NaN
        (100, h(T0, 2.2), 223835, 0.4),                                    # FiO2 as fraction -> 40 %
        (100, h(T0, 1.3), 220050, 130), (100, h(T0, 2.3), 220052, 85),     # arterial BP readings
        (100, h(T0, 9.3), 220051, 60),                                     # ... and later (gap 7 h)
        (100, h(T0, 0.3), 226730, 170), (100, h(T0, 0.3), 226512, 72),     # height, admission weight
        (200, h(T1, 0.5), 220045, 120),
        *extra_chart,
    ]
    text = [  # (stay, time, itemid, text value)
        (100, h(T0, 2.4), 223849, "CMV/ASSIST"), (100, h(T0, 6.4), 223849, "CPAP/PSV"),  # vent mode
        (100, h(T0, 20.2), 223849, "Standby"),                                           # not ventilated
        (100, h(T0, 0.4), 223758, "Full code"), (100, h(T0, 15.5), 223758, "DNR / DNI"),
        (200, h(T1, 6.5), 223758, "Comfort measures only"),
        *extra_text,
    ]
    num = pd.DataFrame(chart, columns=["stay_id", "charttime", "itemid", "valuenum"]).assign(value="")
    txt = pd.DataFrame(text, columns=["stay_id", "charttime", "itemid", "value"]).assign(valuenum=float("nan"))
    pd.concat([num, txt], ignore_index=True).assign(
        subject_id=0, hadm_id=0, valueuom="", storetime=None, caregiver_id=0, warning=0,
    ).to_csv(root / "icu/chartevents.csv.gz", index=False)

    labs = [  # (subject, charttime, storetime, itemid, value)
        (1, h(T0, 1.0), h(T0, 4.5), 50813, 2.0),    # lactate drawn 1:00, result 4:30 -> bin 4
        (1, h(T0, -5.5), h(T0, -5), 50912, 1.1),    # creatinine before ICU -> bin -5
        (1, h(T0, -31), h(T0, -30), 50912, 1.0),    # too early -> dropped
        (1, h(T0, 8.0), h(T0, 8.2), 50971, 4.0),    # potassium (lab machine) ...
        (1, h(T0, 8.0), h(T0, 8.4), 50822, 4.4),    # ... and blood-gas machine -> merged, mean 4.2
        *extra_lab,
    ]
    pd.DataFrame(labs, columns=["subject_id", "charttime", "storetime", "itemid", "valuenum"]).assign(
        labevent_id=0, hadm_id=0, specimen_id=0, value="", valueuom="", flag="", priority="",
        comments="", order_provider_id="", ref_range_lower=0, ref_range_upper=0,
    ).to_csv(root / "hosp/labevents.csv.gz", index=False)
    return root
