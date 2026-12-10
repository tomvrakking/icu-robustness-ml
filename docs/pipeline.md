# The pipeline

```
raw MIMIC-IV ──check_raw──> build_dataset ──> data/processed/<name>/
   (hosp/, icu/)              hourly.parquet   one row per (stay, hour), NaN = not measured
                              labels.parquet   one label column per task, every hour T >= 4
                              split.parquet    train / val / test by patient
        │
        ├─ leakage_checks   label shuffles, future-only inputs: must score at chance
        ├─ tune  (optional) settings chosen on tuning patients -> best.yaml
        ├─ train            summary features -> each model, per task -> data/results/<name>/
        ├─ robustness       corrupt the val hourly table, rebuild features, score again
        └─ figures          data/figures/...
```

`python -m src.run_all` runs check, build, leakage checks and training in that order. It prints aggregates only, and the error messages hide values unless `--show-errors` is given.

## Commands

```bash
# trial and full run (add --test only for the final results)
python -m src.run_all --mimic-dir data/raw/mimiciv/3.1 --name trial --sample-patients 2000
python -m src.run_all --mimic-dir data/raw/mimiciv/3.1 --name full

# retrain on an existing dataset (models: default_models of configs/models.yaml, or --models ..., or --models all)
python -m src.models.train --data data/processed/full --out data/results/full

# tuning, then training with the chosen settings and several seeds
python -m src.models.tune --data data/processed/full --out data/results/full_tuning
python -m src.models.train --data data/processed/full --config data/results/full_tuning/best.yaml \
    --seed 0 --out data/results/full_final/seed0
python -m src.evaluation.seeds --runs data/results/full_final/seed* --before data/results/full \
    --out data/results/full_final
python -m src.visualization.tuning --tuning data/results/full_tuning --results data/results/full_final/seed0

# robustness (experiments of configs/robustness.yaml; --experiments basic | clinical | all | names;
# --filter also scores the models after a plausibility filter at test time)
python -m src.evaluation.robustness --data data/processed/full --results data/results/full
python -m src.evaluation.robustness --data data/processed/full --results data/results/full \
    --experiments all --filter --tag all

# variants (--cache reuses the split event files of the full run)
python -m src.run_all --mimic-dir data/raw/mimiciv/3.1 --name full_no_treat --disable treatments --cache data/interim/full
python -m src.run_all --mimic-dir data/raw/mimiciv/3.1 --name full_happened --time-basis happened --cache data/interim/full
python -m src.run_all --mimic-dir data/raw/mimiciv/3.1 --name full_with_outcome --enable outcome_related --cache data/interim/full

# paired comparison of two runs
python -m src.evaluation.compare --base data/results/full --other data/results/full_with_outcome

# result figures, written to data/figures/results/full/
python -m src.visualization.results --data data/processed/full --results data/results/full \
    --compare data/results/full_with_outcome/compare_vs_full_val.csv

# timelines of single stays (patient data: keep within the team, never share)
python -m src.visualization.patient_timeline --mimic-dir data/raw/mimiciv/3.1 --data data/processed/full --sample 3 --with-event vaso
```

## Modules

- **`src/data/extract.py`**
  - Builds the cohort and the hourly table `(stay_id, hour)`, with NaN where a value was not measured.
  - Bin `h` holds the data available in `[intime+h, intime+h+1)`.
  - By default a record counts from when it was entered (`time_basis: entered`).
- **`src/data/partition.py`**: splits the big event files per batch of stays, so the build fits in memory.
- **`src/data/check_raw.py`**: checks the files (checksums, columns, item ids) before a long run.
- **`src/data/get_demo.py`**: downloads the open MIMIC-IV demo.
- **`src/data/labels.py`**
  - Makes a prediction every hour `T >= 4` using bins `h < T`.
  - The label is an event in `(T, T+H]`, NaN if the stay is not at risk.
- **`src/data/events.py`, `src/data/split.py`**: event times per outcome; the split by patient.
- **`src/data/dataset.py`**: `Dataset`, a processed dataset folder, and `ds.rows(task, split)`, its at-risk prediction times.
- **`src/features/summary.py`**: per variable, the features are:
  - the last value
  - the hours since it
  - stats over the last 24 h
  - stats since arrival.

  A lab's last value is dropped after `lab_hold_hours` (8 h; change it with `--lab-hold-hours`). With `trajectory` (`--trajectory` in `src.models.train`, off by default) it also adds trends over 2 and 6 h, the change from the stay's own baseline, the share of hours past thresholds (MAP < 65, heart rate > 100, ...), the shock index and 6 h urine and fluid totals.
- **`src/features/hold.py`**: can instead keep labs visible in the hourly grid (`grid_lab_hold_hours`, off by default).
- **`src/features/featurizer.py`**: `Featurizer`, which turns an hourly table (clean or corrupted) and prediction times into the feature matrix. It is saved with each model. `make_featurizer` picks it or the Chronos one from `features.kind`.
- **`src/features/chronos.py`**: Chronos-3 features (see [below](#chronos-3-features)).
- **`src/models/registry.py`**: finds a model class from its name in `configs/models.yaml` ([adding-a-model.md](adding-a-model.md)).
- **`src/models/summary_models.py`**: the built-in models:
  - logistic regression, with median, normal-value or iterative imputation plus "missing" flags
  - LightGBM, which handles missing values natively
  - EBM.
- **`src/models/plugins/`**: extra models. `example_model.py` is an empty skeleton to copy.
- **`src/models/train.py`**
  - Trains each model per task. Settings are chosen on `tuning_patients`, which are 15 % of the training patients.
  - The validation set is only used to report.
  - It writes:
    - `metrics.csv`
    - `training_info.csv`: chosen settings, trees, time, memory
    - `learning_curves.csv`
    - one `bundle.joblib` per model.
- **`src/models/tune.py`**
  - Searches the feature settings, then each model listed under `models:` in `configs/tuning.yaml` with its `search`: `c_path` (every C in one fit, for `lr`), `halving` (successive halving, for `lightgbm`) or `grid` (every combination, for `ebm` and any plugin model). A new search is a function decorated with `@register_search`.
  - Each choice keeps the simplest setting within one bootstrap SE of the best.
- **`src/corruption/corruptions.py`**: missing data, sensor artefacts and entry errors on the hourly table. More corruptions go in `plugins/` ([adding-a-corruption.md](adding-a-corruption.md)).
- **`src/evaluation/`**:
  - metrics with patient-level bootstrap CIs
  - leakage checks
  - robustness (`Panel` holds the split's rows and the models; `run_experiments` can also be called from Python)
  - the summary over seeds
  - paired comparison of runs.
- **`src/visualization/`**:
  - result figures, tuning figures and learning curves, robustness figures, stay timelines
  - `style.py`: the shared colours, model labels and figure helpers.

## Chronos-3 features

`features.kind` in `configs/models.yaml` (or `--features` in `src.models.train`) picks the features:
`summary` (default), `chronos`, or `both`. With `chronos`, each variable's last `context_hours`
(48 h) before T go through [Chronos-3 small](https://huggingface.co/amazon/chronos-3-small)
(revision pinned in the `chronos` block). The features per variable are 8 PCA components of its
[REG] token (PCA fitted on training windows), plus the window mean and SD. Missing hours stay
missing (Chronos masks them), and each prediction time gets its own window, so nothing after T
is seen.

It needs a GPU and its own environment (Python 3.10, torch). On Izar:

```bash
module load gcc python                     # Python 3.10
python -m venv .venv-chronos && source .venv-chronos/bin/activate
pip install -r requirements.txt -r requirements-chronos.txt
# the model is downloaded once to ~/.cache/huggingface (on a node with internet)

# environment check (encoder output, batching, leakage, speed), then tests, a smoke run,
# training and robustness, chained in SLURM jobs (bash slurm/chronos_run.sh name first last)
sbatch --qos=debug --time=1:00:00 slurm/chronos.sbatch python -m src.features.chronos --data data/processed/full
bash slurm/chronos_run.sh full_hold8_chronos
```

On a V100 it encodes about 300 windows per second: the full run takes about 4 h to train and a
day for robustness with `--seeds 3`. The model runs in float16, so a window's features change by
about 1e-3 with the other windows in its batch. Robustness then prints `CHECK` for the clean
scores against `metrics.csv` (gap about 5e-5), which is expected.

## Choices so far

- Stays on vasopressors before hour 4 are excluded.
- Deaths more than 24 h after ICU discharge count as survival.
- Every at-risk hour has the same weight.
- `outcome_related` inputs are off.
- `TO CONFIRM` in `configs/data.yaml` marks open questions.
