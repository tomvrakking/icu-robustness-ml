"""Model registry: how a model class is found from its name in configs/models.yaml.

To add a model (docs/adding-a-model.md):
  1. copy src/models/plugins/example_model.py to src/models/plugins/<name>.py,
     write fit and predict, and decorate the class with @register("<name>");
  2. add a block `<name>: {...settings...}` under `models:` in configs/models.yaml.
Training, tuning (with an optional grid in configs/tuning.yaml), robustness and the figures
then use it with no other change; tests/test_model_contract.py checks it on invented data.

A block can reuse another model's class with different settings (`class: lr`), so a variant
needs no code.
"""
from __future__ import annotations

import importlib
import pkgutil
from functools import lru_cache
from typing import Dict, List, Optional, Tuple

import numpy as np

_CLASSES: Dict[str, type] = {}
# keys of a model block that are read by the pipeline, not passed to the model
PIPELINE_KEYS = ("class", "per_task", "mask_missing")


class Model:
    """What every model provides. Subclassing is optional; these methods are the contract.

    fit(X, y, X_val, y_val, patients, names, w=None, w_val=None) -> self
        X: float32 matrix of summary features (NaN = not measured), y: 0/1 labels.
        X_val, y_val: tuning rows (training patients kept out of fitting) for early
        stopping or choosing a setting; never the validation split.
        patients: patient id of each row (to split by patient), names: feature names.
        w, w_val: row weights or None.
    predict(X) -> probabilities of the event, shape (len(X),), between 0 and 1.
    info: dict of what was chosen during fit (saved in training_info.csv as chosen_<key>).
    learning_curve() -> [(x_kind, x, tuning_log_loss), ...] for learning_curves.csv.
    The object is saved with joblib, so keep it picklable (no open files or lambdas).
    """

    info: dict = {}

    def fit(self, X, y, X_val, y_val, patients, names, w=None, w_val=None):
        raise NotImplementedError

    def predict(self, X) -> np.ndarray:
        raise NotImplementedError

    def learning_curve(self) -> list:
        return []


def register(name: str):
    """Class decorator: makes the class available as `name` (and as `class: name`)."""
    def wrap(cls):
        if name in _CLASSES and _CLASSES[name] is not cls:
            raise ValueError(f"model {name!r} is already registered by {_CLASSES[name].__module__}")
        _CLASSES[name] = cls
        cls.registry_name = name
        return cls
    return wrap


@lru_cache(maxsize=None)
def load_plugins() -> None:
    """Imports the built-in models and every module of src/models/plugins (except _*.py)."""
    importlib.import_module("src.models.summary_models")
    from src.models import plugins
    for m in pkgutil.iter_modules(plugins.__path__):
        if not m.name.startswith("_"):
            importlib.import_module(f"src.models.plugins.{m.name}")


def available() -> List[str]:
    load_plugins()
    return sorted(_CLASSES)


def model_class(name: str) -> type:
    load_plugins()
    if name not in _CLASSES:
        raise KeyError(f"no model class {name!r}; registered: {', '.join(available())} "
                       f"(see docs/adding-a-model.md)")
    return _CLASSES[name]


def class_name(name: str, settings: dict) -> str:
    """Registered class of a config block: its `class`, else the block's own name.
    An empty block (`name:` with nothing under it) means the class defaults."""
    return (settings or {}).get("class", name)


def make_model(name: str, settings: dict, seed: int = 0):
    """The model `name` with its config settings (pipeline keys removed)."""
    kwargs = {k: v for k, v in (settings or {}).items() if k not in PIPELINE_KEYS}
    return model_class(class_name(name, settings))(seed=seed, **kwargs)


def model_names(mcfg: dict, requested: Optional[list]) -> List[str]:
    """Models to train: the request, `all` = every block, nothing = default_models."""
    if not requested:
        return list(mcfg.get("default_models") or mcfg["models"])
    if list(requested) == ["all"]:
        return list(mcfg["models"])
    return list(requested)


def check_names(mcfg: dict, names: list) -> None:
    unknown = [n for n in names if n not in mcfg["models"]]
    if unknown:
        raise ValueError(f"unknown models {unknown}; configured in the models config: "
                         f"{', '.join(mcfg['models'])}")
    for n in names:
        model_class(class_name(n, mcfg["models"][n]))


@lru_cache(maxsize=None)
def _display_table() -> dict:
    import yaml

    from src.config import REPO_ROOT
    return yaml.safe_load((REPO_ROOT / "configs" / "models.yaml").read_text()).get("display", {})


def display(name: str, short: bool = False) -> Tuple[str, Optional[str]]:
    """(label, colour) of a model for figures, from `display:` in configs/models.yaml.
    Unknown models keep their name and get a colour from the caller's spare list."""
    d = _display_table().get(name, {})
    label = d.get("label", name)
    return (d.get("short", label) if short else label), d.get("color")


def display_order(names) -> list:
    """`names` in the order of `display:` (unknown names last, alphabetically)."""
    order = list(_display_table())
    return sorted(names, key=lambda n: (order.index(n) if n in order else len(order), n))
