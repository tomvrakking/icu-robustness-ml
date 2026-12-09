# Contributing

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt      # the repo (editable) + pytest
make test                            # or: python -m pytest -q
```

To reproduce the reported numbers exactly, install `requirements-lock.txt` instead. Those are the versions used on the cluster with Python 3.11.

## How to change something

1. Make a branch from `main`.
2. Write a test that fails first. The tests run on invented data (`tests/fake_mimic.py` for raw MIMIC-like files, `tests/helpers.py` for datasets and hourly tables, fixtures in `tests/conftest.py`), never on MIMIC.
3. Make the change. Keep settings in `configs/`, not in the code.
4. Run `make test`. To see the whole chain, run `make demo` on the open demo.
5. Open a pull request with what changed, why, and what you ran. CI runs the tests on Python 3.9 and 3.11, then the demo.

## Where things go

| you add | put it in | checked by |
|---|---|---|
| a model | `src/models/plugins/<name>.py` + `configs/models.yaml` | `tests/test_model_contract.py` |
| a corruption | `src/corruption/plugins/<name>.py` + `configs/robustness.yaml` | `tests/test_corruption_contract.py` |
| an input variable | `configs/data.yaml` (`measurements` or an optional group) | `tests/test_data.py`, `check_raw` |
| a setting for one machine or dataset | `configs/profiles/<name>.yaml` | `tests/test_setup.py` |

The guides are [docs/adding-a-model.md](docs/adding-a-model.md) and [docs/adding-a-corruption.md](docs/adding-a-corruption.md).

## Rules

- **No patient-level data** in commits, issues, pull requests, chats or AI tools: no rows, single predictions or screenshots of single stays ([docs/data.md](docs/data.md)). Aggregate results are fine.
- **No tuning on validation or test.** Settings are chosen on the tuning patients, which are a share of the training patients. The validation set only reports. The test set is scored once, for the final results (`--test`).
- **Colours follow the model, not its rank.** Set them in `display:` of `configs/models.yaml`.
