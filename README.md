# icu-robustness-ml
Robustness evaluation of machine learning models for ICU deterioration prediction using MIMIC-IV.

## Quick start

```bash
pip install -r requirements.txt
python -m src.data.build_dataset --mimic-dir data/raw/mimic-iv-clinical-database-demo-2.2 --out data/processed/demo
python -m pytest -q tests
python -m notebooks.example_pipeline     # worked example on one invented patient

# same dataset WITHOUT treatment inputs (ventilation, sedation, fluids...), to compare models
python -m src.data.build_dataset --mimic-dir data/raw/mimic-iv-clinical-database-demo-2.2 --out data/processed/demo_no_treat --disable treatments

# same dataset with records counted from when they HAPPENED instead of when they were ENTERED
python -m src.data.build_dataset --mimic-dir data/raw/mimic-iv-clinical-database-demo-2.2 --out data/processed/demo_happened --time-basis happened

# timeline figures of individual stays (written to data/figures/, git-ignored, keep within the team)
python -m src.visualization.patient_timeline --mimic-dir data/raw/mimic-iv-clinical-database-demo-2.2 --data data/processed/demo --sample 3 --with-event vaso
```

- `configs/data.yaml` – **all study-design choices**: 58 measurements (vitals incl. a GCS breathing-tube flag, ventilator readings, urine output, 39 labs), switchable input groups (`treatments` and `outcome_related`, both on by default), 7 static inputs, cohort rules, outcomes and horizons, variable groups, split. Every input states its `source` and `kind`. Items marked `TO CONFIRM` are open questions for the supervisors.
- `src/data/extract.py` – cohort + dense hourly table `(stay_id, hour) x inputs`, NaN = not measured. Bin `h` = data *available* in `[intime+h, intime+h+1)`; by default every record counts from when it was entered into the computer (`time_basis: entered`), `happened` gives the optimistic comparison.
- `src/data/events.py` – event-time functions per outcome; a new outcome = a config entry (+ a function if needed).
- `src/data/labels.py` – prediction every hour `T >= 4`; inputs are bins `h < T`; labels in `(T, T+H]`; NaN = not at risk.
- `src/data/split.py` – patient-level train/val/test split, saved with the dataset.
- `src/corruption/corruptions.py` – reproducible corruptions of the hourly table: missing data (random, monitor block, dropped variable/group, lab panel), sensor artefacts (spikes, noise, drift, detached sensor), manual entry errors (decimal, digit swap, unit). Sizes in training-set std units.
- `src/visualization/patient_timeline.py` – one figure per ICU stay: vitals, urine output, labs and treatments on a shared time axis with prediction start, first vasopressor start and death marked, for intuition.
- `tests/` – runs on synthetic data and an invented 2-patient MIMIC folder, including a test that future data cannot change past hours.

Outputs go to `data/` (git-ignored). Never commit or share patient-level data.
