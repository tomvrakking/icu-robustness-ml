# icu-robustness-ml
Robustness evaluation of machine learning models for ICU deterioration prediction using MIMIC-IV.

## Quick start

```bash
pip install -r requirements.txt
python -m src.data.build_dataset --mimic-dir data/raw/mimic-iv-clinical-database-demo-2.2 --out data/processed/demo
python -m pytest -q tests
python -m notebooks.example_pipeline     # worked example on one invented patient
```

- `configs/data.yaml` – **all study-design choices**: variables + item ids, plausible ranges, cohort rules, outcomes and horizons, variable groups, split. Items marked `TO CONFIRM` are open questions for the supervisors.
- `src/data/extract.py` – cohort + dense hourly table `(stay_id, hour) x 19 variables`, NaN = not measured. Bin `h` = data *available* in `[intime+h, intime+h+1)`; labs use `storetime`.
- `src/data/events.py` – event-time functions per outcome; a new outcome = a config entry (+ a function if needed).
- `src/data/labels.py` – prediction every hour `T >= 4`; inputs are bins `h < T`; labels in `(T, T+H]`; NaN = not at risk.
- `src/data/split.py` – patient-level train/val/test split, saved with the dataset.
- `src/corruption/corruptions.py` – reproducible corruptions of the hourly table: missing data (random, monitor block, dropped variable/group, lab panel), sensor artefacts (spikes, noise, drift, detached sensor), manual entry errors (decimal, digit swap, unit). Sizes in training-set std units.
- `tests/` – runs on synthetic data and an invented 2-patient MIMIC folder, including a test that future data cannot change past hours.

Outputs go to `data/` (git-ignored). Never commit or share patient-level data.
