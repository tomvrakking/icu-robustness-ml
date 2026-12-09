"""Run the whole pipeline: check files, build dataset, leakage checks, train.

    python -m src.run_all --mimic-dir data/raw/mimiciv/3.1 --name trial --sample-patients 2000
    python -m src.run_all --mimic-dir data/raw/mimiciv-demo/2.2 --name demo --profile demo

Errors only show the type and line, since messages can contain patient values
(use --show-errors to see them).
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import traceback
from pathlib import Path

import yaml

from src.config import REPO_ROOT, load_data_config, load_model_config


def safe_error(e: BaseException) -> str:
    lines = [f"{Path(f.filename).name}:{f.lineno} in {f.name}" for f in traceback.extract_tb(e.__traceback__)]
    return f"{type(e).__name__} at " + " <- ".join(reversed(lines[-8:]))


def peak_gb() -> float:
    try:
        import resource  # not available on Windows
    except ImportError:
        return float("nan")
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / (1e9 if sys.platform == "darwin" else 1e6)


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--mimic-dir", type=Path, required=True)
    p.add_argument("--name", required=True, help="name of the output folders")
    p.add_argument("--data-root", type=Path, default=REPO_ROOT / "data")
    p.add_argument("--sample-patients", type=int, default=None)
    p.add_argument("--models", nargs="+", default=None,
                   help="model blocks of the models config; all = every one (default: default_models)")
    p.add_argument("--models-config", type=Path, default=None)
    p.add_argument("--profile", default=None,
                   help="configs/profiles/<name>.yaml (e.g. demo for the 100-patient demo)")
    p.add_argument("--disable", action="append", default=[], metavar="GROUP")
    p.add_argument("--enable", action="append", default=[], metavar="GROUP")
    p.add_argument("--time-basis", choices=["entered", "happened"], default=None)
    p.add_argument("--lab-hold-hours", type=int, default=None, metavar="HOURS",
                   help="hours a lab value stays usable as the last value (0 = no limit; "
                        "default from the models config)")
    p.add_argument("--cache", type=Path, default=None)
    p.add_argument("--skip-build", action="store_true", help="reuse data/processed/<name>")
    p.add_argument("--skip-leakage", action="store_true")
    p.add_argument("--test", action="store_true", help="also score the test set")
    p.add_argument("--show-errors", action="store_true", help="full error messages")
    a = p.parse_args(argv)

    if os.sep in a.name or a.name in (".", ".."):
        p.error("--name must be a plain folder name")
    data = a.data_root / "processed" / a.name
    out = a.data_root / "results" / a.name

    def check():
        from src.data.check_raw import check as check_raw
        problems, warnings = check_raw(a.mimic_dir, cfg)
        for w in warnings:
            print("  WARNING", w)
        for x in problems:
            print("  PROBLEM", x)
        if problems:
            raise SystemExit(1)
        print("  files OK")

    def build():
        from src.data.build_dataset import build as build_data
        build_data(a.mimic_dir, data, cfg, a.sample_patients,
                   cache=a.cache or a.data_root / "interim" / a.name)

    def leakage():
        from src.evaluation.leakage_checks import run_checks
        run_checks(data, mcfg)

    def train():
        from src.data.dataset import Dataset
        from src.models.train import print_results, run
        ds = Dataset(data)
        print_results(run(ds, mcfg, out, models, ds.cfg.label_columns, with_test=a.test))

    from src.models.train import set_lab_hold
    cfg = load_data_config(profile=a.profile).with_groups(enable=a.enable, disable=a.disable)
    if a.time_basis:
        cfg.raw["timing"]["time_basis"] = a.time_basis
    mcfg = load_model_config(a.models_config, a.profile)
    set_lab_hold(mcfg, a.lab_hold_hours)
    from src.models.registry import check_names, model_names
    models = model_names(mcfg, a.models)
    try:
        check_names(mcfg, models)
    except (ValueError, KeyError) as e:
        p.error(str(e))
    steps = ([] if a.skip_build else [("check raw files", check), ("build dataset", build)]) \
        + ([] if a.skip_leakage else [("leakage checks", leakage)]) + [("train models", train)]
    for i, (name, fn) in enumerate(steps, 1):
        t0 = time.time()
        print(f"\n=== {i}/{len(steps)} {name}", flush=True)
        try:
            fn()
        except SystemExit:
            print("stopped: fix the problems above")
            return 1
        except Exception as e:
            if a.show_errors:
                raise
            print(f"FAILED in '{name}': {safe_error(e)}")
            return 1
        print(f"=== {name}: done in {(time.time() - t0) / 60:.1f} min, peak memory {peak_gb():.1f} GB",
              flush=True)
    print("\nall steps done; results in", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
