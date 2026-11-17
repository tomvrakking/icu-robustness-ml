"""Load the study-design config (configs/data.yaml)."""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Optional, Sequence

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_CONFIG = REPO_ROOT / "configs" / "data.yaml"


@dataclass
class DataConfig:
    raw: dict
    path: Optional[Path] = None

    # --- sections -----------------------------------------------------------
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
    def chart_variables(self) -> dict:
        return self.raw["chart_variables"]

    @property
    def lab_variables(self) -> dict:
        return self.raw["lab_variables"]

    @property
    def derived(self) -> dict:
        return self.raw.get("derived", {})

    @property
    def groups(self) -> dict:
        return self.raw.get("variable_groups", {})

    # --- derived variable lists ---------------------------------------------
    @property
    def _components(self) -> set:
        return {c for d in self.derived.values() for c in d["sum_of"]}

    @property
    def vitals(self) -> list:
        """Chart-based columns of the final hourly table (after derivations)."""
        return [v for v in self.chart_variables if v not in self._components] + list(self.derived)

    @property
    def labs(self) -> list:
        return list(self.lab_variables)

    @property
    def treatment_variables(self) -> dict:
        return self.raw.get("treatment_variables") or {}

    @property
    def treatments(self) -> list:
        return list(self.treatment_variables)

    @property
    def measured_variables(self) -> list:
        """Vitals + labs: the measurements (default target of corruptions)."""
        return self.vitals + self.labs

    @property
    def dynamic_variables(self) -> list:
        """All time-varying columns of the hourly table (treatments only if enabled)."""
        return self.vitals + self.labs + self.treatments

    @property
    def static_variables(self) -> list:
        return list(self.raw["static_variables"])

    @property
    def label_columns(self) -> list:
        return [f"{name}_{h}h" for name, o in self.outcomes.items() for h in o["horizons"]]

    def resolve(self, names: Sequence[str]) -> list:
        """Expand group names (e.g. 'blood_pressure') into variables, keep order, no duplicates."""
        out: list = []
        for n in names:
            for v in self.groups.get(n, [n]):
                if v not in out:
                    out.append(v)
        return out


def load_data_config(path: Optional[Path] = None) -> DataConfig:
    path = Path(path) if path else DEFAULT_DATA_CONFIG
    return _load(str(path.resolve()))


@lru_cache(maxsize=None)
def _load(path: str) -> DataConfig:
    with open(path) as f:
        return DataConfig(yaml.safe_load(f), Path(path))
