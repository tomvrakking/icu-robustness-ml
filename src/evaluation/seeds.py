"""Results of the same models trained with several seeds.

    python -m src.evaluation.seeds --runs data/results/full_final/seed0 ... \
        [--before data/results/full ...] --out data/results/full_final

Each seed changes the training rows, the tuning patients and the model seeds. Writes the
mean, SD, min and max over seeds of the validation metrics (and the gain over the --before
runs, e.g. the untuned settings; several runs are averaged) and of the robustness changes, plus robustness figures with
the mean change and the range of the per-seed 95 % intervals.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.evaluation.metrics import METRICS
from src.evaluation.robustness import EXPERIMENTS, METRICS as ROBUST_METRICS
from src.visualization.robustness import plot_robustness

KEYS = ["task", "model"]


def metrics_over_seeds(runs: list, split: str = "val", before=None) -> pd.DataFrame:
    m = pd.concat([pd.read_csv(Path(r) / "metrics.csv").assign(run=str(r)) for r in runs])
    m = m[m["split"] == split]
    g = m.groupby(KEYS, sort=False)[list(METRICS)]
    out = g.mean().add_suffix("_mean").join(g.std().add_suffix("_sd")).join(
        g.min().add_suffix("_min")).join(g.max().add_suffix("_max"))
    out.insert(0, "seeds", m.groupby(KEYS, sort=False)["run"].nunique())
    out = out.reset_index()
    if before:
        before = [before] if isinstance(before, (str, Path)) else before
        b = pd.concat([pd.read_csv(Path(r) / "metrics.csv") for r in before])
        b = b[b["split"] == split].groupby(KEYS)[list(METRICS)].mean().add_suffix("_before")
        out = out.join(b, on=KEYS)
        for x in METRICS:
            out[f"{x}_gain"] = out[f"{x}_mean"] - out[f"{x}_before"]  # lower is better for brier
    return out


def robustness_over_seeds(runs: list, tag: str = "val") -> pd.DataFrame:
    files = [Path(r) / "robustness" / f"robustness_{tag}.csv" for r in runs]
    r = pd.concat([pd.read_csv(f) for f in files if f.exists()])
    keys = ["experiment", "corruption", "param", "level", "task", "model", "rows"]
    g = r.groupby(keys, sort=False)
    out = g[[f"{x}_delta" for x in ROBUST_METRICS]].agg(["mean", "std"])
    out.columns = [f"{a}{'' if b == 'mean' else '_sd_seeds'}" for a, b in out.columns]
    lo = g[[f"{x}_delta_lo" for x in ROBUST_METRICS]].min()
    hi = g[[f"{x}_delta_hi" for x in ROBUST_METRICS]].max()
    out = out.join(lo).join(hi).reset_index()
    out["n_draws"] = g.size().to_numpy()  # seeds
    return out


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--runs", type=Path, nargs="+", required=True)
    p.add_argument("--before", type=Path, nargs="+", default=None,
                   help="run(s) to compare with, averaged (e.g. untuned, or the baseline seeds)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--split", choices=["val", "test"], default="val")
    a = p.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    m = metrics_over_seeds(a.runs, a.split, a.before)
    m.to_csv(a.out / f"seeds_metrics_{a.split}.csv", index=False)
    cols = KEYS + ["seeds"] + [c for x in METRICS for c in (f"{x}_mean", f"{x}_sd")] + \
        [c for c in m.columns if c.endswith("_gain")]
    print(m[cols].round(4).to_string(index=False))
    if any((Path(r) / "robustness" / f"robustness_{a.split}.csv").exists() for r in a.runs):
        r = robustness_over_seeds(a.runs, a.split)
        r.to_csv(a.out / f"seeds_robustness_{a.split}.csv", index=False)
        exps = {k: v for k, v in EXPERIMENTS.items() if k in set(r["experiment"])}
        for x in ROBUST_METRICS:
            plot_robustness(r, x, exps, a.out / f"seeds_robustness_{x}_{a.split}.png",
                 title=f"Change in {x.upper()} vs clean data (affected predictions; mean over "
                       f"{r['n_draws'].max()} seeds; band = range of the per-seed 95 % intervals)")
    print("->", a.out)


if __name__ == "__main__":
    main()
