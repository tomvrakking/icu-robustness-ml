# Benchmarking time-series models for robust ICU event prediction

ICU data from bedside monitors, lab tests and medication systems are often incomplete or contain artefacts. Clinical prediction models, however, are usually developed on curated data. This project measures how the performance of ICU event prediction models changes when data quality degrades.

On MIMIC-IV, the pipeline makes a prediction every hour of each ICU stay, using only data recorded before that hour:
- vasopressor start within 4 h (`vaso_4h`) and within 12 h (`vaso_12h`)
- death within 24 h (`mortality_24h`)

The project has four parts:
1. **A leakage-safe pipeline.** It builds an hourly table per stay, splits by patient, and runs leakage checks.
2. **A framework for simulating missing and corrupted measurements.** The simulation is controlled and reproducible. It covers basic corruptions (values removed at random, monitor gaps, spikes) and clinical scenarios (SpO2 probe off, arterial line flush and offset, electrical interference, missing or late labs, fewer measurements at night, decimal and unit errors). An optional plausibility filter at test time shows how much simple cleaning recovers.
3. **A comparison of models** on discrimination (AUROC, AUPRC) and on calibration (Brier score, reliability curves).
4. **Robustness.** It measures the drop in performance when the corruptions are applied to held-out patients at increasing strength. Nothing is retrained for this test.

So far there are three models: logistic regression, LightGBM and EBM (an explainable boosting machine). They are trained on summary features, or on features from the pretrained time-series model Chronos-3 (GPU, own environment, see [docs/pipeline.md](docs/pipeline.md#chronos-3-features)). Recurrent networks and other foundation models (for example TimesFM) are planned. New models and new corruptions plug in without changing the pipeline (see [Extend it](#extend-it)).

## Try it on the open MIMIC-IV demo

The [MIMIC-IV demo](https://physionet.org/content/mimic-iv-demo/2.2/) has 100 patients and is open access, so you don't need credentialed access. You need Python 3.10 or newer.

```bash
git clone https://github.com/tomvrakking/icu-robustness-ml.git && cd icu-robustness-ml
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
make test         # tests on invented data (~1 min)
make demo         # downloads the demo (~8 MB), builds, trains, robustness, figures
```

Without `make`, run the same steps by hand:

```bash
python -m src.data.get_demo                                    # -> data/raw/mimiciv-demo/2.2
python -m src.run_all --mimic-dir data/raw/mimiciv-demo/2.2 --name demo --profile demo
python -m src.evaluation.robustness --data data/processed/demo --results data/results/demo --bootstrap 50
python -m src.visualization.results --data data/processed/demo --results data/results/demo
```

The results go to these folders:
- `data/results/demo/`: `metrics.csv`, one folder per task and model, and `robustness/` with the curves.
- `data/figures/results/demo/`: the result figures.

With 100 patients the scores only show that the pipeline runs. They say nothing about the models. `mortality_24h` is skipped with a message because it has too few deaths. The computation takes 2 to 3 minutes on a laptop. With installation, tests and download, count about 10 minutes (depending on the connection).

[`notebooks/walkthrough.ipynb`](notebooks/walkthrough.ipynb) walks through the same steps one at a time on the demo. It shows what each table looks like and how to add a model.

## Run on the full MIMIC-IV

1. Get credentialed access to [MIMIC-IV 3.1](https://physionet.org/content/mimiciv/3.1/) on PhysioNet. Put the files in `data/raw/mimiciv/3.1/` (`hosp/`, `icu/` and `SHA256SUMS.txt`).
2. Run a trial on 2,000 patients, then the full run. The full run needs about 64 GB of memory, so it is normally done on a cluster ([docs/cluster.md](docs/cluster.md)).

```bash
python -m src.run_all --mimic-dir data/raw/mimiciv/3.1 --name trial --sample-patients 2000
python -m src.run_all --mimic-dir data/raw/mimiciv/3.1 --name full
python -m src.evaluation.robustness --data data/processed/full --results data/results/full
```

Every step can also be run on its own: tuning, training with several seeds, comparing two runs, figures. [docs/pipeline.md](docs/pipeline.md) lists the commands and what each module does.

## Extend it

| To add | Do | Guide |
|---|---|---|
| a model | one file in `src/models/plugins/` + a block in `configs/models.yaml` | [docs/adding-a-model.md](docs/adding-a-model.md) |
| a variant of a model (other settings) | a block with `class: lr` in `configs/models.yaml`, no code | [docs/adding-a-model.md](docs/adding-a-model.md#a-variant-without-code) |
| a corruption | one file in `src/corruption/plugins/` + an experiment in `configs/robustness.yaml` | [docs/adding-a-corruption.md](docs/adding-a-corruption.md) |
| an outcome (event to predict) | a function with `@event` in `src/data/events.py` + a block under `outcomes:` in `configs/data.yaml` (a new horizon is one number there) | [docs/pipeline.md](docs/pipeline.md#modules) |
| other settings for a machine or dataset | a profile in `configs/profiles/` (`--profile name`) | [docs/configuration.md](docs/configuration.md) |

Then train and score your model. Training, tuning (with an optional grid), robustness and the figures pick up the new model without other changes:

```bash
python -m src.models.train --data data/processed/demo --out data/results/demo --models lr my_model
```

The contract tests (`tests/test_model_contract.py`, `tests/test_corruption_contract.py`) check every configured model and experiment automatically.

## Repository map

```
configs/        data.yaml (cohort, inputs, outcomes), models.yaml, tuning.yaml, robustness.yaml, profiles/
src/data/       raw files -> hourly table, outcome events, labels and split; dataset loader (+ get_demo, check_raw)
src/features/   summary or Chronos-3 features per prediction hour (featurizer, lab hold)
src/models/     registry, built-in models, plugins/, train, tune
src/corruption/ corruptions of the hourly table, plugins/
src/evaluation/ metrics with patient bootstrap, robustness, seeds, comparisons, leakage checks
src/visualization/ result, robustness, tuning and timeline figures; shared style
slurm/          scripts for the EPFL Jed cluster
docs/           pipeline, configuration, data, cluster, adding a model or corruption
```

## Data and privacy

MIMIC-IV is credentialed data. Never commit, upload or paste patient-level data into issues, chats or AI tools. That includes rows, single predictions, and screenshots of single stays. Aggregate results are fine. Everything under `data/` is ignored by git. [docs/data.md](docs/data.md) has the details and the citations.
Trained models are not included, as they are derived from credentialed data. They are rebuilt with the commands above.

## License

The code is under the [MIT License](LICENSE). MIMIC-IV is not covered by it: the data keeps its PhysioNet terms.
