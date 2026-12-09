"""EXAMPLE: the skeleton of an extra model. Empty on purpose; not part of any run.

How to add a model (docs/adding-a-model.md):
  1. Copy this file to src/models/plugins/<your_name>.py (every module here is imported
     automatically, except files starting with `_`).
  2. Change the name in @register("...") and fill in __init__, fit and predict below.
  3. Add a settings block under `models:` in configs/models.yaml (there is a commented
     `example_model:` block to copy), and optionally a label and colour under `display:`.
  4. Check it:  python -m pytest tests/test_model_contract.py -k <your_name>
     Train it:  python -m src.models.train --data data/processed/demo --out data/results/demo \
                    --models lr <your_name>
     Tuning (a grid in configs/tuning.yaml), robustness and the figures then use it with no
     other change.
"""
from __future__ import annotations

import numpy as np

from src.models.registry import Model, register


@register("example_model")  # the name used in configs/models.yaml and --models
class ExampleModel(Model):

    def __init__(self, some_setting: int = 3, seed: int = 0):
        """Every key of the model's block in configs/models.yaml arrives here as a keyword
        argument (give each a default: an empty block means "all defaults"). `seed` always
        arrives: use it for every random choice so the same seed gives the same model."""
        self.some_setting, self.seed = some_setting, seed

    def fit(self, X, y, X_val, y_val, patients, names, w=None, w_val=None):
        """Train on the training rows and return self.

        X        float32 array (rows, features): summary features, one row per stay and
                 prediction hour. NaN = not measured: impute it (median, flags...) or use a
                 method that accepts NaN.
        y        0/1 labels (event within the task's horizon).
        X_val    tuning rows (training patients kept out of fitting) with labels y_val: for
                 early stopping or choosing a setting. Never the validation split.
        patients patient id of each row of X, to split by patient yourself.
        names    feature names, e.g. heart_rate__last, lactate__since.
        w, w_val row weights, or None.

        Typical steps:
          1. prepare X (fill NaN, scale...) and remember what you learnt (e.g. medians),
             since predict must prepare new rows the same way;
          2. fit the underlying model, with n_jobs=n_cpus() from src.models.summary_models
             if it runs in parallel (only the cores of the job, not the whole cluster node);
          3. set self.info = {...}: what was chosen (saved in training_info.csv).
        """
        raise NotImplementedError("write the training of your model here")

    def predict(self, X) -> np.ndarray:
        """Probability of the event for each row of X: shape (len(X),), between 0 and 1.
        Prepare X exactly as in fit (rows where every value is missing must still work)."""
        raise NotImplementedError("write the prediction of your model here")

    # Optional: learning_curve() -> [(x_kind, x, tuning_log_loss), ...] for
    # learning_curves.csv (e.g. the tuning loss per number of trees).
    # The model is saved with joblib: keep it picklable (no open files or lambdas).
