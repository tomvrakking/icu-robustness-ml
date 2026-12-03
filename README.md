# icu-robustness-ml
Robustness of ML models for ICU deterioration prediction (vasopressor start, mortality) on MIMIC-IV.

## Quick start

```bash
pip install -r requirements.txt
python -m pytest -q tests                # runs on invented data only
python -m notebooks.example_pipeline     # small example on one invented patient

# trial on 2,000 random patients: checks the files, builds the dataset, leakage checks, models
python -m src.run_all --mimic-dir data/raw/mimiciv/3.1 --name trial --sample-patients 2000

# full run (needs about 64 GB of memory; add --test only for the final results)
python -m src.run_all --mimic-dir data/raw/mimiciv/3.1 --name full

# retrain on an existing dataset
python -m src.models.train --data data/processed/full --out data/results/full

# tuning, then training with the chosen settings and several seeds
python -m src.models.tune --data data/processed/full --out data/results/full_tuning
python -m src.models.train --data data/processed/full --config data/results/full_tuning/best.yaml \
    --seed 0 --out data/results/full_final/seed0
python -m src.evaluation.seeds --runs data/results/full_final/seed* --before data/results/full \
    --out data/results/full_final
python -m src.visualization.tuning --tuning data/results/full_tuning --results data/results/full_final/seed0

# all of it on Jed, in chained jobs (checks, build, tune, one job per seed, summary)
bash slurm/full_run.sh full

# then, on the same seeds: all training rows (--max-train-rows all), trend features (--trajectory), both
bash slurm/improve_run.sh full

# variants (--cache reuses the split event files of the full run)
python -m src.run_all --mimic-dir data/raw/mimiciv/3.1 --name full_no_treat --disable treatments --cache data/interim/full
python -m src.run_all --mimic-dir data/raw/mimiciv/3.1 --name full_happened --time-basis happened --cache data/interim/full
python -m src.run_all --mimic-dir data/raw/mimiciv/3.1 --name full_with_outcome --enable outcome_related --cache data/interim/full

# paired comparison of two runs
python -m src.evaluation.compare --base data/results/full --other data/results/full_with_outcome

# result figures, written to data/figures/results/full/
python -m src.visualization.results --data data/processed/full --results data/results/full \
    --compare data/results/full_with_outcome/compare_vs_full_val.csv

# timelines of single stays (patient data, keep within the team)
python -m src.visualization.patient_timeline --mimic-dir data/raw/mimiciv/3.1 --data data/processed/full --sample 3 --with-event vaso
```

## Code

- `configs/data.yaml`: dataset settings (inputs, optional input groups, cohort, outcomes, split). `TO CONFIRM` marks open questions.
- `configs/models.yaml`: features, training caps, hyperparameters, bootstrap. Settings are chosen on `tuning_patients` (15 % of the training patients), so validation is only used to report.
- `configs/tuning.yaml`: search of `src/models/tune.py` (feature grid, C grid, LightGBM successive halving, EBM grid). Each choice keeps the simplest setting within one bootstrap SE of the best.
- `src/data/extract.py`: cohort and hourly table `(stay_id, hour)`, NaN = not measured. Bin `h` holds data available in `[intime+h, intime+h+1)`; by default a record counts from when it was entered (`time_basis: entered`).
- `src/data/partition.py`: splits the big event files per batch of stays so the build fits in memory. `src/data/check_raw.py` checks the files first.
- `src/data/labels.py`: a prediction every hour `T >= 4` using bins `h < T`; label = event in `(T, T+H]`, NaN if not at risk.
- `src/data/events.py`, `src/data/split.py`: event times per outcome, split by patient.
- `src/corruption/corruptions.py`: missing data, sensor artefacts and entry errors on the hourly table.
- `src/features/summary.py`: per variable, last value, hours since, last 24 h stats and stats since arrival. A lab's last value is dropped after `lab_hold_hours` (8 h; `--lab-hold-hours` to change it). With `trajectory` (`--trajectory`), also trends over 2 and 6 h, change from the stay's own baseline, share of hours past thresholds (MAP < 65, heart rate > 100, ...), shock index and 6 h urine and fluid totals. `src/features/hold.py` can instead keep labs visible in the hourly grid (`grid_lab_hold_hours`, off by default).
- `src/models/`: logistic regression, LightGBM and EBM, and the training script.
- `src/evaluation/`: metrics with patient-level bootstrap CIs, leakage checks, paired comparison of runs.
- `src/visualization/`: result figures, tuning figures and learning curves, stay timelines.
- `src/run_all.py`: runs everything and prints aggregates only.

Each training run also writes `training_info.csv` (chosen settings, trees, time, memory) and `learning_curves.csv` (tuning loss per tree or per C).

Choices so far: stays on vasopressors before hour 4 are excluded, deaths more than 24 h after ICU discharge count as survival, every at-risk hour has the same weight, and `outcome_related` inputs are off.

All outputs go to `data/` (git-ignored). Never commit or share patient-level data.
