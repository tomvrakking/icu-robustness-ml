# Configuration

Settings are in four files under `configs/`. No setting is hard-coded in the scripts.

| file | what | read by |
|---|---|---|
| `data.yaml` | cohort rules, inputs (item ids), optional input groups, outcomes, split | `run_all`, build, every later step via the copy saved with the dataset |
| `models.yaml` | `default_models`, features, training caps, one block per model, `display` (figure labels and colours), bootstrap | `run_all`, `train`, `tune` |
| `tuning.yaml` | feature search, one search per model (`c_path`, `halving`, `grid`) with its budget, the recheck; `quick` = tiny budgets for smoke tests | `tune` |
| `robustness.yaml` | robustness experiments and which run by default | `robustness` |

A run copies the config it used next to its outputs: `data_config.yaml` in `data/processed/<name>/`, and `models_config.yaml` in `data/results/<name>/`. You can always see what produced a result.

## Profiles

A profile is a small file in `configs/profiles/` that overrides a few keys for one situation, such as a dataset or a machine. It can have up to three sections: `data`, `models` and `tuning`. Each section changes only the keys it names in the matching file.

```yaml
# configs/profiles/demo.yaml
data:
  split: {stratify: any_event}
models:
  training: {tuning_patients: 0.3}
  evaluation: {n_bootstrap: 100}
tuning:
  n_bootstrap: 50
```

```bash
python -m src.run_all --mimic-dir data/raw/mimiciv-demo/2.2 --name demo --profile demo
python -m src.models.train --data data/processed/demo --out data/results/demo --profile demo
python -m src.models.tune  --data data/processed/demo --out data/results/demo_tuning --profile demo
```

`--profile` takes a name in `configs/profiles/` or a path to a `.yaml` file. A test checks that every profile only names keys that exist, so a typo fails loudly instead of being ignored.

## Command-line overrides

- `run_all`: `--enable` / `--disable` an optional input group, `--time-basis happened`, `--lab-hold-hours`, `--models-config`.
- `train`: `--config` (for example a tuning `best.yaml`), `--models`, `--tasks`, `--seed`, `--lab-hold-hours`.
- `robustness`: `--config`, `--experiments`, `--models`, `--seeds`, `--bootstrap`, `--max-patients`.

Each script lists all its options with `--help`.
