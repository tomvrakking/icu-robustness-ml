"""Loads configs/data.yaml, and the profiles of configs/profiles/ (docs/configuration.md)."""
from __future__ import annotations

import copy
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Iterable, Optional, Sequence

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_CONFIG = REPO_ROOT / "configs" / "data.yaml"
DEFAULT_MODEL_CONFIG = REPO_ROOT / "configs" / "models.yaml"
DEFAULT_TUNING_CONFIG = REPO_ROOT / "configs" / "tuning.yaml"
PROFILE_DIR = REPO_ROOT / "configs" / "profiles"


@dataclass
class DataConfig:
    raw: dict
    path: Optional[Path] = None

    @property
    def timing(self) -> dict:
        return self.raw["timing"]

    @property
    def cohort(self) -> dict:
        return self.raw["cohort"]

    @property
    def outcomes(self) -> dict:
        return self.raw["outcomes"]

    @property
    def split(self) -> dict:
        return self.raw["split"]

    @property
    def groups(self) -> dict:
        return self.raw.get("variable_groups", {})

    @property
    def measurements(self) -> dict:
        """Inputs that are always used."""
        return self.raw["measurements"]

    @property
    def optional_groups(self) -> dict:
        return self.raw.get("optional_groups") or {}

    @property
    def enabled_groups(self) -> list:
        return [g for g, spec in self.optional_groups.items() if spec.get("enabled")]

    @property
    def optional_variables(self) -> dict:
        """Optional inputs of the enabled groups."""
        out = {}
        for g in self.enabled_groups:
            out.update(self.optional_groups[g]["variables"])
        return out

    @property
    def all_variable_specs(self) -> dict:
        """All inputs that are switched on."""
        return {**self.measurements, **self.optional_variables}

    def spec(self, name: str) -> dict:
        for g in self.optional_groups.values():
            if name in g["variables"]:
                return g["variables"][name]
        return self.measurements[name]

    def _by_source(self, sources: Iterable[str]) -> list:
        return [n for n, s in self.measurements.items() if s["source"] in sources]

    @property
    def vitals(self) -> list:
        """Chart and urine output measurements."""
        return self._by_source(["chart", "output"])

    @property
    def labs(self) -> list:
        return self._by_source(["lab"])

    @property
    def measured_variables(self) -> list:
        """Measurements (default target of the corruptions)."""
        return list(self.measurements)

    @property
    def optional(self) -> list:
        return list(self.optional_variables)

    @property
    def dynamic_variables(self) -> list:
        """Time-varying columns of the hourly table."""
        return self.measured_variables + self.optional

    @property
    def static_variables(self) -> list:
        return list(self.raw["static_variables"])

    @property
    def label_columns(self) -> list:
        return [f"{name}_{h}h" for name, o in self.outcomes.items() for h in o["horizons"]]

    def resolve(self, names: Sequence[str]) -> list:
        """Expand group names into variables."""
        out: list = []
        for n in names:
            for v in self.groups.get(n, [n]):
                if v not in out:
                    out.append(v)
        return out

    def with_groups(self, enable: Sequence[str] = (), disable: Sequence[str] = ()) -> "DataConfig":
        raw = copy.deepcopy(self.raw)
        for g in list(enable) + list(disable):
            if g not in raw.get("optional_groups", {}):
                raise KeyError(f"unknown optional group {g!r}; known: {list(self.optional_groups)}")
        for g in enable:
            raw["optional_groups"][g]["enabled"] = True
        for g in disable:
            raw["optional_groups"][g]["enabled"] = False
        cfg = DataConfig(raw, self.path)
        cfg.check()
        return cfg

    def check(self) -> None:
        """Make sure no input uses an outcome item id."""
        outcome_items = {i for o in self.outcomes.values() for i in o.get("itemids", [])}
        specs = dict(self.measurements)
        for g in self.optional_groups.values():
            specs.update(g["variables"])
        for name, spec in specs.items():
            items = set(spec.get("itemids", []))
            for comp in (spec.get("components") or {}).values():
                items |= set(comp)
            overlap = outcome_items & items
            if overlap:
                raise ValueError(f"input {name!r} uses outcome item ids {sorted(overlap)}: "
                                 "this would leak the label into the inputs")


def load_data_config(path: Optional[Path] = None, profile: Optional[str] = None) -> DataConfig:
    path = Path(path) if path else DEFAULT_DATA_CONFIG
    cfg = _load(str(path.resolve()))
    if not profile:
        return cfg
    cfg = DataConfig(with_profile(cfg.raw, profile, "data"), cfg.path)
    cfg.check()
    return cfg


def deep_merge(a: dict, b: dict) -> dict:
    """`a` with the values of `b` put in, nested dicts merged key by key (a is unchanged)."""
    out = copy.deepcopy(a)
    for k, v in b.items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) \
            else copy.deepcopy(v)
    return out


def profiles() -> list:
    return sorted(p.stem for p in PROFILE_DIR.glob("*.yaml"))


def load_profile(profile: str) -> dict:
    """A profile: a name in configs/profiles/ or a path to a yaml file with optional
    `data`, `models` and `tuning` sections that override those config files."""
    path = Path(profile) if str(profile).endswith((".yaml", ".yml")) else \
        PROFILE_DIR / f"{profile}.yaml"
    if not path.exists():
        raise SystemExit(f"no profile {profile!r}; available: {', '.join(profiles())} "
                         f"(or a path to a .yaml file)")
    return yaml.safe_load(path.read_text()) or {}


def load_model_config(path: Optional[Path] = None, profile: Optional[str] = None) -> dict:
    """configs/models.yaml (or `path`) with the profile's `models` section applied."""
    raw = yaml.safe_load(Path(path or DEFAULT_MODEL_CONFIG).read_text())
    return with_profile(raw, profile, "models")


def load_tuning_config(path: Optional[Path] = None, profile: Optional[str] = None,
                       quick: bool = False) -> dict:
    """configs/tuning.yaml (or `path`) with the profile's `tuning` section applied; its
    `quick` section (tiny budgets for smoke tests) is applied only with quick=True."""
    raw = with_profile(yaml.safe_load(Path(path or DEFAULT_TUNING_CONFIG).read_text()), profile,
                       "tuning")
    small = raw.pop("quick", None) or {}
    return deep_merge(raw, small) if quick else raw


def with_profile(base: dict, profile: Optional[str], section: str) -> dict:
    """`base` (the content of a config file) with the profile's `section` applied."""
    if not profile:
        return base
    return deep_merge(base, load_profile(profile).get(section) or {})


@lru_cache(maxsize=None)
def _load(path: str) -> DataConfig:
    with open(path) as f:
        cfg = DataConfig(yaml.safe_load(f), Path(path))
    cfg.check()
    return cfg
