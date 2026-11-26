# icu-robustness-ml
Robustness evaluation of machine learning models for ICU deterioration prediction using MIMIC-IV.

## Quick start

```bash
pip install -r requirements.txt
python -m pytest -q tests                # invented data only
python -m notebooks.example_pipeline     # worked example on one invented patient

# trial on 2,000 random patients: checks the files, builds the dataset, leakage checks, models
python -m src.run_all --mimic-dir data/raw/mimiciv/3.1 --name trial --sample-patients 2000

# everything (ask for 64 GB of memory; add --test for the final results only)
python -m src.run_all --mimic-dir data/raw/mimiciv/3.1 --name full

# train again on an already built dataset
python -m src.models.train --data data/processed/full --out data/results/full

# variants, each compared with the default; --cache reuses the split event files
python -m src.run_all --mimic-dir data/raw/mimiciv/3.1 --name full_no_treat --disable treatments --cache data/interim/full
python -m src.run_all --mimic-dir data/raw/mimiciv/3.1 --name full_happened --time-basis happened --cache data/interim/full
python -m src.run_all --mimic-dir data/raw/mimiciv/3.1 --name full_with_outcome --enable outcome_related --cache data/interim/full

# paired comparison of two runs on the same patients (difference with 95 % CI)
python -m src.evaluation.compare --base data/results/full --other data/results/full_with_outcome

# result figures (cohort, metrics, ROC/PR, calibration, run comparison) -> data/figures/results/full/
python -m src.visualization.results --data data/processed/full --results data/results/full \
    --compare data/results/full_with_outcome/compare_vs_full_val.csv

# timeline figures of individual stays (written to data/figures/, git-ignored, keep within the team)
python -m src.visualization.patient_timeline --mimic-dir data/raw/mimiciv/3.1 --data data/processed/full --sample 3 --with-event vaso
```

- `configs/data.yaml` – **all study-design choices**: 58 measurements (vitals incl. a GCS breathing-tube flag, ventilator readings, urine output, 39 labs), switchable input groups (`treatments` on, `outcome_related` off by default), 7 static inputs, cohort rules, outcomes and horizons, variable groups, split. Every input states its `source` and `kind`. Items marked `TO CONFIRM` are open questions for the supervisors.
- `src/data/extract.py` – cohort + dense hourly table `(stay_id, hour) x inputs`, NaN = not measured. Bin `h` = data *available* in `[intime+h, intime+h+1)`; by default every record counts from when it was entered into the computer (`time_basis: entered`), `happened` gives the optimistic comparison.
- `src/data/partition.py` – reads each big event file once and splits it per batch of stays, so memory does not grow with the number of patients. `src/data/check_raw.py` checks files, checksums and item ids first.
- `src/run_all.py` – the whole pipeline; prints aggregates only.
- `src/data/events.py` – event-time functions per outcome; a new outcome = a config entry (+ a function if needed).
- `src/data/labels.py` – prediction every hour `T >= 4`; inputs are bins `h < T`; labels in `(T, T+H]`; NaN = not at risk.
- `src/data/split.py` – patient-level train/val/test split, saved with the dataset.
- `src/corruption/corruptions.py` – reproducible corruptions of the hourly table: missing data (random, monitor block, dropped variable/group, lab panel), sensor artefacts (spikes, noise, drift, detached sensor), manual entry errors (decimal, digit swap, unit). Sizes in training-set std units.
- `src/visualization/patient_timeline.py` – one figure per ICU stay: vitals, urine output, labs and treatments on a shared time axis with prediction start, first vasopressor start and death marked, for intuition.
- `configs/models.yaml` – feature windows, training-row cap, hyperparameters, bootstrap settings.
- `src/features/summary.py` – per prediction time and variable: latest value and its age, last-24 h statistics, statistics since arrival; only bins `h < T`. Works on clean and corrupted hourly tables.
- `src/models/` – logistic regression, LightGBM and EBM behind one interface, and the training script. Preprocessing is fitted on training patients only.
- `src/evaluation/` – AUROC, AUPRC, Brier and reliability with patient-level bootstrap CIs; leakage checks; `compare.py` for paired run-vs-run differences.
- Decisions of 2026-11-25: stays already on vasopressors before hour 4 are left out; a death counts for mortality only up to 24 h after ICU discharge; every at-risk hour counts once, so longer stays weigh more (`weighting: none` in `configs/models.yaml`; per-stay weighting inflated the event rate ~10x and was dropped); `outcome_related` inputs are off by default (removing them cost <= 0.002 AUROC).
- `tests/` – runs on synthetic data and an invented 2-patient MIMIC folder, including a test that future data cannot change past hours.

Outputs go to `data/` (git-ignored). Never commit or share patient-level data.
