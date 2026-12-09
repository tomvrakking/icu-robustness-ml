# Adding a model

A model is a class with `fit` and `predict`, registered under a name, plus a settings block in `configs/models.yaml`. Training, tuning, robustness, the seed summary and the figures then use it with no other change. The repo has an empty skeleton to start from, [`src/models/plugins/example_model.py`](../src/models/plugins/example_model.py). Its comments say what each argument holds and what each method must do. A matching settings block is commented out in `configs/models.yaml`, so the skeleton is not part of any run.

## 1. Write the class

```bash
cp src/models/plugins/example_model.py src/models/plugins/my_model.py
```

```python
from src.models.registry import Model, register

@register("my_model")                 # the name used in configs/models.yaml and --models
class MyModel(Model):
    def __init__(self, depth=3, seed=0):   # every key of the config block arrives here; seed always does
        self.depth, self.seed = depth, seed

    def fit(self, X, y, X_val, y_val, patients, names, w=None, w_val=None):
        ...                            # X: float32, NaN = not measured. Handle the NaN.
        self.info = {"depth": self.depth}   # saved in training_info.csv as chosen_<key>
        return self

    def predict(self, X):
        return ...                     # probability of the event, shape (len(X),)
```

What each argument is:

| argument | content |
|---|---|
| `X`, `y` | summary features of the training rows (one row per stay and prediction hour), 0/1 labels |
| `X_val`, `y_val` | tuning rows: training patients kept out of fitting. Use them for early stopping or to choose a setting. They are never the validation split. |
| `patients` | patient id of each row, if you split by patient yourself |
| `names` | feature names, e.g. `heart_rate__last`, `lactate__since` |
| `w`, `w_val` | row weights, or `None` |

Optional: `learning_curve()` returns `[(x_kind, x, tuning_log_loss), ...]`, which goes into `learning_curves.csv`.

Keep the object picklable (no open files or lambdas), because it is saved with joblib and reloaded by the robustness step. Every module in `src/models/plugins/` is imported automatically, except files starting with `_`.

## 2. Add its settings

```yaml
# configs/models.yaml
models:
  my_model:
    depth: 3

display:                               # optional: name and colour in the figures
  my_model: {label: My model, color: "#6a4ce2"}
```

## 3. Check and run it

```bash
python -m pytest tests/test_model_contract.py -k my_model     # fit/predict contract on invented data
python -m src.models.train --data data/processed/demo --out data/results/demo --models lr my_model
python -m src.evaluation.robustness --data data/processed/demo --results data/results/demo --models my_model
```

The contract test checks that, on invented data:
- `fit` returns the model
- predictions are finite and between 0 and 1, one per row
- rows where every value is missing still get a prediction
- the same seed gives the same model
- a saved and reloaded model predicts the same.

To train it every time, add it to `default_models` in `configs/models.yaml`. On the cluster, run `MODELS="lr lightgbm ebm my_model" bash slurm/full_run.sh`.

## Tuning it (optional)

Add an entry under `models:` in `configs/tuning.yaml`. With `search: grid`, `src.models.tune` tries every combination. Put each list in order from simplest to most complex: among the settings within one bootstrap SE of the best, the simplest is kept, per task.

```yaml
models:
  my_model:
    search: grid
    fit_rows: 300000
    grid:
      depth: [2, 3, 5]
```

The choice is written to `best.yaml` as `per_task` settings, and `train --config best.yaml` uses it.

## A variant without code

To use another model's class with different settings, add a block with `class:`:

```yaml
models:
  lr: &lr                     # &lr names this block so others can copy it
    C: [0.0001, 0.001, 0.01]
  lr_median: {<<: *lr, class: lr, imputation: median}   # lr's settings, median imputation
```

`<<: *lr` copies the settings of `lr`, and `class: lr` uses its code. A variant shares the tuning of its class.

## Not covered: sequence models

The contract gives models the summary features (one row per prediction hour). A model that reads the hourly sequence itself, such as a GRU or a transformer, would need a second interface that receives the hourly table and the prediction times. The robustness step would also need to pass it the corrupted hourly table instead of rebuilt features. This is a possible next step, not built yet.
