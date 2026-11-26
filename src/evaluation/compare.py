"""Compare two result folders on the same patients (aggregates only).

    python -m src.evaluation.compare --base data/results/full --other data/results/full_no_outcome
        [--split val] [--n-bootstrap 500]

For every task x model present in both, the predictions are matched row by row
(stay_id, pred_hour) and the difference other - base of AUROC, AUPRC and Brier is
bootstrapped over patients with the SAME resamples for both (paired), which is much tighter
than comparing two separate confidence intervals. Row weights (w) of the base run are used.
Writes <other>/compare_vs_<base name>_<split>.csv.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.metrics import METRICS, _Ranked, bootstrap_weights

KEY = ["stay_id", "pred_hour"]


def compare_predictions(base: pd.DataFrame, other: pd.DataFrame, n_bootstrap: int = 500,
                        seed: int = 0) -> dict:
    d = base.merge(other[KEY + ["y", "p"]], on=KEY, suffixes=("", "_other"))
    if len(d) == 0:
        raise ValueError("the two runs share no prediction rows")
    if not (d["y"] == d["y_other"]).all():
        raise ValueError("the two runs have different labels for the same rows")
    w = d["w"].to_numpy(float) if "w" in d else np.ones(len(d))
    a, b = _Ranked(d["y"], d["p"]), _Ranked(d["y"], d["p_other"])
    pa, pb = a(w), b(w)
    out = {"rows": len(d), "rows_only_base": len(base) - len(d), "rows_only_other": len(other) - len(d),
           "patients": d["subject_id"].nunique()}
    diffs = []
    for c in bootstrap_weights(d["subject_id"], n_bootstrap, seed):
        ra, rb = a(c * w), b(c * w)
        diffs.append({m: rb[m] - ra[m] for m in METRICS})
    diffs = pd.DataFrame(diffs, columns=METRICS)
    for m in METRICS:
        ok = diffs[m].dropna()
        out[f"{m}_base"], out[f"{m}_other"], out[f"{m}_diff"] = pa[m], pb[m], pb[m] - pa[m]
        enough = n_bootstrap > 0 and len(ok) >= 0.95 * n_bootstrap
        lo, hi = np.percentile(ok, [2.5, 97.5]) if enough else (np.nan, np.nan)
        out[f"{m}_diff_lo"], out[f"{m}_diff_hi"] = lo, hi
    return out


def compare_runs(base: Path, other: Path, split: str = "val", n_bootstrap: int = 500,
                 seed: int = 0) -> pd.DataFrame:
    rows = []
    for f in sorted(Path(base).glob(f"*/*/predictions_{split}.parquet")):
        task, model = f.parent.parent.name, f.parent.name
        g = Path(other) / task / model / f.name
        if not g.exists():
            continue
        r = compare_predictions(pd.read_parquet(f), pd.read_parquet(g), n_bootstrap, seed)
        rows.append({"task": task, "model": model, "split": split, **r})
    return pd.DataFrame(rows)


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--base", type=Path, required=True)
    a.add_argument("--other", type=Path, required=True)
    a.add_argument("--split", default="val", choices=["val", "test"])
    a.add_argument("--n-bootstrap", type=int, default=500)
    a.add_argument("--seed", type=int, default=0)
    a = a.parse_args()
    res = compare_runs(a.base, a.other, a.split, a.n_bootstrap, a.seed)
    if res.empty:
        raise SystemExit("no task x model with predictions in both folders")
    out = a.other / f"compare_vs_{a.base.name}_{a.split}.csv"
    res.to_csv(out, index=False)
    cols = ["task", "model", "rows", "auroc_base", "auroc_other", "auroc_diff", "auroc_diff_lo",
            "auroc_diff_hi", "auprc_diff", "auprc_diff_lo", "auprc_diff_hi"]
    print(f"other ({a.other.name}) - base ({a.base.name}), {a.split} patients, paired 95 % CI:")
    print(res[cols].round(3).to_string(index=False))
    if (res["rows_only_base"] > 0).any() or (res["rows_only_other"] > 0).any():
        print("note: some rows are in only one run (different cohort?); compared on shared rows")
    print("->", out)


if __name__ == "__main__":
    main()
