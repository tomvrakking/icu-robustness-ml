"""Robustness curves: models trained on clean data, scored on corrupted data.

    python -m src.evaluation.robustness --data data/processed/full --results data/results/full
        [--results data/results/full_imputation] [--split val] [--seeds 1] [--bootstrap 200]
        [--experiments basic | clinical | all | <names>] [--filter]
        [--config configs/robustness.yaml]
        [--spike-fracs 0.05 0.2 0.5] [--max-patients 3000] [--tag NAME]

Uses the models saved by src.models.train (results/<task>/<model>/bundle.joblib), with their
own featurizer. Only the patients of --split (val by default; test only for final results)
are corrupted; features are rebuilt from the corrupted hourly table and the same models are
scored again. Nothing is retrained.

basic (default):
  random_missing  fraction of observed measurements removed            0, 0.25, 0.5, 0.75
  monitor_gap     hours of monitor vitals lost (one gap per stay)      0, 1, 3, 6, 12
  spike_size      5 % of values shifted by +/- k training-set SDs      0, 3, 5, 10
  spike_frac      a fraction of values shifted by +/- 5 SDs            0, 0.05, 0.2, 0.5
clinical (what goes wrong on a ward; see corruptions.py):
  probe_off       SpO2 probe off: SpO2 reads the bottom of its range   hours 0, 1, 3, 6
  art_flush       arterial line flushed: very high pressures for 1 h   share of stays 0, .25, .5, 1
  bp_offset       transducer at the wrong height: pressures off by     mmHg 0, 10, 20, 30 (6 h)
  interference    electrical interference on all monitor signals, 1 h  SDs 0, 3, 5, 10
  lab_gap         no lab results for a block of hours                  hours 0, 12, 24, 48
  lab_delay       every lab result arrives late                        hours 0, 2, 4, 8
  night_sparse    fewer measurements between 0 and 6 o'clock           fraction 0, .25, .5, .75
  entry_error     decimal point misplaced (x10 or /10) in manual        fraction 0, .01, .05, .1
                  entries and labs
  unit_error      whole stays with temperature in F instead of C       share of stays 0, .1, .25, .5

Experiments and groups live in configs/robustness.yaml; a new corruption plugs in there
(docs/adding-a-corruption.md).

--filter adds, for every experiment marked `filterable`, the same models after a plausibility
filter at test time (values outside the configured ranges set to missing), shown as dashed
lines and as "<model>+filter" in the tables.

Only measured values are corrupted (yes/no flags such as gcs_verbal_unscorable and the
optional treatment inputs are left alone; flags built from readings follow them, see
corruptions.sync_flags). Each setting is scored on (a) all at-risk predictions and (b) those
whose input history contains a corrupted cell ("affected"), clean vs corrupted on the SAME
rows, with a paired patient-level bootstrap. With --seeds N each setting is redrawn N times;
the point is the mean change and the interval pools the bootstrap replicates of all draws.

Sanity checks, printed and saved: level 0 must change nothing; the share of values hit must
match the request; clean scores must equal the ones in metrics.csv (models load correctly);
with --filter, the filter must remove nothing from the clean data (filtered models are always
compared with filtered clean data).
A histogram of one variable before/after the spikes is saved, and a summary table (change
in AUPRC at the strongest level, mean of the tasks). Aggregate outputs only.
"""
from __future__ import annotations

import argparse
import inspect
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml

from src.config import REPO_ROOT
from src.corruption.corruptions import (CORRUPTIONS, FILTERED, apply, fit_scales,
                                        plausibility_filter)
from src.evaluation.metrics import Ranked, bootstrap_weights
from src.data.dataset import Dataset
from src.models.registry import display_order
from src.visualization.robustness import plot_histograms, plot_pages

METRICS = ("auroc", "auprc")
CLEAN = "clean"  # experiment name of the check row of the filter on clean data
DEFAULT_ROBUSTNESS_CONFIG = REPO_ROOT / "configs" / "robustness.yaml"


VARIABLE_SETS = ("measured", "manual_and_labs")  # named values of `variables:`
CONTEXT = ("scales", "clock")  # passed to every corruption whose function takes them


def load_experiments(path: Path = DEFAULT_ROBUSTNESS_CONFIG) -> dict:
    """The experiments of configs/robustness.yaml, each checked against the registry."""
    exps = yaml.safe_load(Path(path).read_text())["experiments"]
    for name, spec in exps.items():
        spec.setdefault("extra", {})
        spec.setdefault("title", name)
        if spec["corruption"] not in CORRUPTIONS:
            raise ValueError(f"experiment {name!r}: no corruption {spec['corruption']!r}; "
                             f"registered: {', '.join(sorted(CORRUPTIONS))}")
        v = spec.get("variables")
        if not (v is None or isinstance(v, list) or v in VARIABLE_SETS):
            raise ValueError(f"experiment {name!r}: `variables` must be one of "
                             f"{', '.join(VARIABLE_SETS)} or a list of variables")
    return exps


def load_groups(path: Path = DEFAULT_ROBUSTNESS_CONFIG) -> dict:
    """Named groups of experiments, plus `all` (every experiment, in file order)."""
    d = yaml.safe_load(Path(path).read_text())
    groups = {k: list(v) for k, v in (d.get("groups") or {}).items()}
    for g, names in groups.items():
        unknown = [n for n in names if n not in d["experiments"]]
        if unknown:
            raise ValueError(f"group {g!r}: unknown experiments {unknown}")
    groups["all"] = list(d["experiments"])
    return groups


def resolve_experiments(names: list, experiments: dict = None, groups: dict = None) -> list:
    """Experiment and group names -> experiment names, in order, without repeats."""
    experiments = EXPERIMENTS if experiments is None else experiments
    groups = GROUPS if groups is None else groups
    out = []
    for n in names:
        for e in groups.get(n, [n]):
            if e not in experiments:
                raise SystemExit(f"unknown experiment {e}; choose from {list(experiments)} "
                                 f"or the groups {list(groups)}")
            if e not in out:
                out.append(e)
    return out


def default_experiments(path: Path = DEFAULT_ROBUSTNESS_CONFIG) -> list:
    return resolve_experiments(yaml.safe_load(Path(path).read_text())["run"],
                               load_experiments(path), load_groups(path))


def variable_sets(cfg, columns) -> dict:
    """The named variable sets of `variables:`, restricted to the table's columns."""
    values = value_variables(cfg, columns)
    manual_labs = set(cfg.resolve(["manual_entries"])) | set(cfg.labs)
    return {"measured": values, "manual_and_labs": [v for v in values if v in manual_labs]}


def takes(corruption: str) -> set:
    """The context arguments (scales, clock) the corruption's function accepts."""
    params = inspect.signature(CORRUPTIONS[corruption]).parameters
    return {c for c in CONTEXT if c in params}


def corruption_kwargs(spec: dict, level, sets: dict, context: dict) -> dict:
    """Arguments of one corruption call: the level, the fixed extras, the variables the
    experiment asks for, and the context (training scales, admission clock) the function
    takes."""
    kw = {spec["param"]: level, **spec["extra"]}
    v = spec.get("variables")
    if v is not None:
        kw["variables"] = sets[v] if isinstance(v, str) else list(v)
    for c in takes(spec["corruption"]):
        kw[c] = context[c]
    return kw


def admission_clock(data: Path) -> dict:
    """stay_id -> clock hour of ICU admission (from stays.parquet), or {} if unknown."""
    f = Path(data) / "stays.parquet"
    if not f.exists():
        return {}
    st = pd.read_parquet(f, columns=["stay_id", "intime"])
    t = pd.to_datetime(st["intime"])
    return dict(zip(st["stay_id"], t.dt.hour + t.dt.minute / 60))


EXPERIMENTS = load_experiments()
GROUPS = load_groups()


# --- loading -----------------------------------------------------------------------------
def load_bundles(results: list, tasks: list, models=None) -> dict:
    """{(task, model key): bundle} from one or more results folders of src.models.train."""
    out = {}
    for folder in results:
        for task in tasks:
            for f in sorted(Path(folder, task).glob("*/bundle.joblib")):
                name = f.parent.name
                if models and name not in models:
                    continue
                key = name if (task, name) not in out else f"{Path(folder).name}/{name}"
                out[task, key] = joblib.load(f)
    if not out:
        raise SystemExit(f"no trained models found in {results} for tasks {tasks}")
    return out


def featurizer_signature(feat) -> tuple:
    return tuple(feat.names), repr(sorted(feat.settings.items()))


def value_variables(cfg, columns) -> list:
    """Measured variables that hold values (yes/no flags left out), present in the table."""
    return [v for v, s in cfg.measurements.items()
            if s.get("kind") != "derived_flag" and v in columns]


# --- which predictions see a corrupted cell ----------------------------------------------
def affected_rows(res, keys: pd.DataFrame, window=None) -> np.ndarray:
    """True for prediction rows (stay_id, pred_hour) whose inputs (hours < T; only the last
    `window` hours if window is set) contain a corrupted cell."""
    d = res.data[["stay_id", "hour"]].copy()
    d["hit"] = res.mask.any(axis=1).to_numpy().astype(np.int64)
    d["cum"] = d.groupby("stay_id")["hit"].cumsum()
    if window is not None:
        d["cum"] = d["cum"] - d.groupby("stay_id")["cum"].shift(window).fillna(0)
    d["pred_hour"] = d["hour"] + 1
    m = keys[["stay_id", "pred_hour"]].merge(d[["stay_id", "pred_hour", "cum"]],
                                             on=["stay_id", "pred_hour"], how="left")
    return m["cum"].fillna(0).to_numpy() > 0


# --- metrics -----------------------------------------------------------------------------
def paired(y, p0, p1, groups, n_boot: int, seed: int):
    """(clean, corrupted, bootstrap replicates of the change) per metric, or None."""
    y = np.asarray(y, float)
    if len(y) == 0 or y.min() == y.max():
        return None
    r0, r1 = Ranked(y, p0), Ranked(y, p1)
    a, b = r0(), r1()
    boots = {m: [] for m in METRICS}
    for c in bootstrap_weights(groups, n_boot, seed):
        x0, x1 = r0(c), r1(c)
        for m in METRICS:
            if not (np.isnan(x0[m]) or np.isnan(x1[m])):
                boots[m].append(x1[m] - x0[m])
    return {m: (a[m], b[m], np.asarray(boots[m])) for m in METRICS}


def summarise(draws: list) -> dict:
    draws = [d for d in draws if d is not None]
    out = {"n_draws": len(draws)}
    for m in METRICS:
        if not draws:
            out.update({f"{m}_{s}": np.nan for s in ("clean", "corrupt", "delta", "delta_lo",
                                                      "delta_hi", "delta_sd_draws")})
            continue
        deltas = np.array([d[m][1] - d[m][0] for d in draws])
        pooled = np.concatenate([d[m][2] for d in draws])
        lo, hi = np.percentile(pooled, [2.5, 97.5]) if len(pooled) else (np.nan, np.nan)
        out.update({f"{m}_clean": np.mean([d[m][0] for d in draws]),
                    f"{m}_corrupt": np.mean([d[m][1] for d in draws]),
                    f"{m}_delta": deltas.mean(), f"{m}_delta_lo": lo, f"{m}_delta_hi": hi,
                    f"{m}_delta_sd_draws": deltas.std() if len(deltas) > 1 else np.nan})
    return out


# --- the rows of the split and the models ------------------------------------------------
class Panel:
    """Prediction times of one split (optionally a random subset of patients), their hourly
    table, and every trained model, to predict on clean or corrupted copies of that table."""

    def __init__(self, ds: Dataset, bundles: dict, tasks: list, split: str,
                 max_patients=None, seed: int = 0, clock: dict = None):
        self.ds, self.bundles, self.tasks = ds, bundles, tasks
        self.models = list(dict.fromkeys(k for _, k in bundles))
        self.feats, self.sig_of = {}, {}
        for bk, b in bundles.items():
            sig = featurizer_signature(b["featurizer"])
            self.feats.setdefault(sig, b["featurizer"])
            self.sig_of[bk] = sig
        # history the features look at: everything since arrival unless full_history is off
        settings = [f.settings for f in self.feats.values()]
        self.window = None if any(s["full_history"] for s in settings) else \
            max(s["window_hours"] for s in settings)
        rows = {t: ds.rows(t, split) for t in tasks}
        if max_patients:
            pats = np.unique(np.concatenate([r["subject_id"].to_numpy() for r in rows.values()]))
            if len(pats) > max_patients:
                keep = set(np.random.default_rng(seed).choice(pats, max_patients, replace=False))
                rows = {t: r[r["subject_id"].isin(keep)].reset_index(drop=True)
                        for t, r in rows.items()}
        self.rows = rows
        self.keys = (pd.concat([r[["stay_id", "pred_hour"]] for r in rows.values()])
                     .drop_duplicates().sort_values(["stay_id", "pred_hour"]).reset_index(drop=True))
        self.pos = {t: self.keys.reset_index().merge(r[["stay_id", "pred_hour"]],
                                                     on=["stay_id", "pred_hour"], how="right")
                    ["index"].to_numpy() for t, r in rows.items()}
        self.stays = self.keys["stay_id"].unique()
        self.hourly = ds.hourly[ds.hourly["stay_id"].isin(self.stays)] \
            .sort_values(["stay_id", "hour"]).reset_index(drop=True)
        train_stays = ds.split.loc[ds.split["split"] == "train", "stay_id"]
        self.sets = variable_sets(ds.cfg, self.hourly.columns)
        self.values = self.sets["measured"]
        self.context = {"scales": fit_scales(ds.hourly[ds.hourly["stay_id"].isin(train_stays)],
                                             variables=self.values, cfg=ds.cfg),
                        "clock": clock or {}}

    def predict(self, hourly: pd.DataFrame, chunk: int = 200_000) -> dict:
        """{(task, model): predictions on the task's rows}, in slices to save memory."""
        out = {bk: np.empty(len(self.keys)) for bk in self.bundles}
        for a0 in range(0, len(self.keys), chunk):
            ks = self.keys.iloc[a0:a0 + chunk]
            X = {sig: f(hourly, self.ds.static, ks) for sig, f in self.feats.items()}
            for bk, b in self.bundles.items():
                out[bk][a0:a0 + chunk] = b["model"].predict(X[self.sig_of[bk]])
        return {bk: out[bk][self.pos[bk[0]]] for bk in self.bundles}


# --- clean and corrupted scores ----------------------------------------------------------
def score_clean(panel: Panel) -> tuple:
    """Clean predictions and their AUROC / AUPRC per task and model."""
    p0 = panel.predict(panel.hourly)
    rows = []
    for (t, k), pr in p0.items():
        r = Ranked(panel.rows[t]["y"].to_numpy(), pr)()
        rows.append({"task": t, "model": k, "rows": len(pr), "auroc": r["auroc"],
                     "auprc": r["auprc"]})
    return p0, pd.DataFrame(rows)


def gap_to_saved_metrics(clean: pd.DataFrame, results: list, split: str):
    """Largest |clean AUROC - AUROC in metrics.csv|: the models must load as trained."""
    saved = [pd.read_csv(Path(f) / "metrics.csv") for f in results
             if (Path(f) / "metrics.csv").exists()]
    if not saved:
        return None
    saved = pd.concat(saved)
    saved = saved[saved["split"] == split][["task", "model", "auroc"]]
    m = clean.merge(saved, on=["task", "model"], suffixes=("", "_saved"))
    return float((m["auroc"] - m["auroc_saved"]).abs().max()) if len(m) else None


def filter_clean(panel: Panel, p0: dict) -> tuple:
    """Clean predictions after the plausibility filter, and how many clean values it removed
    (0 on a dataset built by build_dataset: then the clean predictions are reused)."""
    filtered, removed = plausibility_filter(panel.hourly, panel.ds.cfg)
    return (p0 if removed == 0 else panel.predict(filtered)), removed


def score_corrupted(panel: Panel, p0: dict, exp: str, spec: dict, level, seed: int,
                    n_boot: int, p0_filtered: dict = None) -> tuple:
    """One corruption draw: {(task, model, rows): (paired result, n rows, n events)} for all
    and affected rows, the check row (share of values hit), and the CorruptionResult. Given
    p0_filtered (clean predictions after the filter) and a `filterable` experiment, the models
    are also scored after the plausibility filter, as "<model>+filter", against filtered
    clean data."""
    kw = corruption_kwargs(spec, level, panel.sets, panel.context)
    res = apply(panel.hourly, spec["corruption"], seed=seed, cfg=panel.ds.cfg, **kw)
    tcols = [c for c in res.mask.columns if c in panel.values]
    observed = int(panel.hourly[tcols].notna().to_numpy().sum())
    hit = int(res.mask[tcols].to_numpy().sum())
    aff = affected_rows(res, panel.keys, panel.window)
    out = {}

    def score(p1: dict, base: dict, suffix: str = "") -> None:
        for (t, k), pr in p1.items():
            y, g = panel.rows[t]["y"].to_numpy(), panel.rows[t]["subject_id"].to_numpy()
            for rows_name, sel in (("all", np.ones(len(y), bool)),
                                   ("affected", aff[panel.pos[t]])):
                out[t, k + suffix, rows_name] = (
                    paired(y[sel], base[t, k][sel], pr[sel], g[sel], n_boot, seed),
                    int(sel.sum()), int(y[sel].sum()))

    p1 = panel.predict(res.data)
    score(p1, p0)
    removed = None
    if p0_filtered is not None and spec.get("filterable"):
        filtered, removed = plausibility_filter(res.data, panel.ds.cfg)
        reuse = removed == 0 and p0_filtered is p0
        score(p1 if reuse else panel.predict(filtered), p0_filtered, FILTERED)
    check = {"experiment": exp, "level": level, "seed": seed, "observed_values": observed,
             "values_hit": hit, "share_hit": hit / max(observed, 1),
             "requested_share": kw.get("frac") if spec.get("check_share") else None,
             "removed_by_filter": removed}
    return out, check, res, float(aff.mean())


def run_experiments(panel: Panel, experiments: dict, seeds: int = 1, n_boot: int = 200,
                    seed: int = 0, hist_variable: str = "heart_rate",
                    use_filter: bool = False) -> tuple:
    """Every level of every experiment (`seeds` draws per level, one at level 0).
    Returns (results table, clean scores, checks table, histogram samples)."""
    p0, clean = score_clean(panel)
    print("clean scores:")
    print(clean.round(3).to_string(index=False), flush=True)
    draws, checks, hist = {}, [], []
    p0f = None
    if use_filter:
        p0f, removed = filter_clean(panel, p0)
        checks.append({"experiment": CLEAN, "level": 0, "removed_by_filter": removed})
    ref = display_order(panel.models)[0]  # model whose changes are printed while running
    for exp, spec in experiments.items():
        for lev in spec["levels"]:
            for s in range(1 if lev == 0 else seeds):
                t1 = time.time()
                scored, check, res, affected = score_corrupted(panel, p0, exp, spec, lev,
                                                               seed + s, n_boot, p0f)
                checks.append(check)
                for (t, k, rn), d in scored.items():
                    draws.setdefault((exp, lev, t, k, rn), []).append(d)
                if (spec["corruption"] == "spikes" and lev != 0 and s == 0
                        and hist_variable in res.data and panel.hourly[hist_variable].notna().any()):
                    hist.append((f"{spec['title'].split('(')[0].strip()}: {spec['param']}={lev}",
                                 panel.hourly[hist_variable].dropna().to_numpy(),
                                 res.data[hist_variable].dropna().to_numpy()))
                _report(exp, spec, lev, seed + s, check, affected, draws, panel.tasks, ref, t1)
    res = pd.DataFrame([{"experiment": exp, "corruption": experiments[exp]["corruption"],
                         "param": experiments[exp]["param"], "level": lev, "task": t, "model": k,
                         "rows": rn, "n_rows": d[0][1], "n_events": d[0][2],
                         **summarise([x[0] for x in d])}
                        for (exp, lev, t, k, rn), d in draws.items()])
    return res, clean, pd.DataFrame(checks), hist


def _report(exp, spec, lev, seed, check, affected, draws, tasks, ref, t1) -> None:
    share = f"cells changed = {check['share_hit']:.1%} of observed values"
    if check["requested_share"] is not None:
        share += f" (requested {check['requested_share']:.0%})"
    if check["removed_by_filter"] is not None:
        share += f", filter removed {check['removed_by_filter']}"
    parts = []
    for t in tasks:
        d = draws.get((exp, lev, t, ref, "all"), [(None,)])[-1][0]
        parts.append(f"{t} {d['auroc'][1] - d['auroc'][0]:+.3f}" if d else f"{t} n/a")
    print(f"  {exp} {spec['param']}={lev} seed={seed}: {affected:.0%} of predictions"
          f" affected, {share}; {ref} change in AUROC: {', '.join(parts)} "
          f"({time.time() - t1:.0f}s)", flush=True)


# --- sanity checks and outputs -----------------------------------------------------------
def sanity_checks(res: pd.DataFrame, checks: pd.DataFrame, worst_saved=None) -> None:
    """Level 0 changes nothing; the share of values hit matches the request; the clean
    scores match metrics.csv (printed, OK / CHECK / PROBLEM)."""
    zero = res[(res.level == 0) & (res.rows == "all")]
    worst = float(np.nanmax(np.abs(zero[[f"{m}_delta" for m in METRICS]].to_numpy()))) \
        if len(zero) else 0.0
    print(f"SANITY level 0 (no corruption): largest change = {worst:.2e} -> "
          f"{'OK' if worst < 1e-9 else 'PROBLEM: corrupting nothing changed the predictions'}")
    fr = checks[(checks.experiment != CLEAN) & checks.requested_share.notna()
                & (checks.level != 0)]
    if len(fr):
        gap = (fr.share_hit - fr.requested_share).abs()
        # allowed: 3 binomial SDs (random draw), at least 0.5 percentage point
        q = fr.requested_share.astype(float)
        tol = np.maximum(0.005, 3 * np.sqrt(q * (1 - q) / fr.observed_values.clip(lower=1)))
        print(f"SANITY share of values hit vs requested: largest gap {gap.max():.2%} -> "
              f"{'OK' if (gap <= tol).all() else 'CHECK'}")
    for n in checks.loc[checks.experiment == CLEAN, "removed_by_filter"]:
        print(f"SANITY plausibility filter on clean data: {int(n)} values removed -> "
              f"{'OK' if n == 0 else 'CHECK (clean data has out-of-range values; filtered models are compared with filtered clean data)'}")
    if worst_saved is not None:
        print(f"SANITY clean AUROC vs metrics.csv: largest gap {worst_saved:.1e} -> "
              f"{'OK' if worst_saved < 1e-6 else 'CHECK (models or data differ from training)'}")


def summary_table(res: pd.DataFrame, experiments: dict, metric: str = "auprc") -> pd.DataFrame:
    """Change at the strongest level of each experiment (affected predictions, mean of the
    tasks): models x experiments, ready for a slide."""
    rows = []
    for exp, spec in experiments.items():
        top = max(spec["levels"])
        d = res[(res.experiment == exp) & (res.level == top) & (res.rows == "affected")]
        for k, g in d.groupby("model"):
            rows.append({"model": k, "experiment": f"{exp} ({spec['param']}={top})",
                         "change": g[f"{metric}_delta"].mean()})
    if not rows:
        return pd.DataFrame()
    t = pd.DataFrame(rows).pivot(index="model", columns="experiment", values="change")
    return t[[c for c in [f"{e} ({experiments[e]['param']}={max(experiments[e]['levels'])})"
                          for e in experiments] if c in t.columns]]


def save_outputs(out: Path, tag: str, res, clean, checks, hist, experiments: dict,
                 hist_variable: str, groups: list = ()) -> None:
    """CSV tables, summary, and one figure page per group of experiments (`groups`: lists of
    experiment names kept apart, e.g. basic and clinical)."""
    out.mkdir(parents=True, exist_ok=True)
    res.to_csv(out / f"robustness_{tag}.csv", index=False)
    clean.to_csv(out / f"clean_{tag}.csv", index=False)
    checks.to_csv(out / f"checks_{tag}.csv", index=False)
    summ = summary_table(res, experiments)
    if len(summ):
        summ.to_csv(out / f"summary_auprc_{tag}.csv")
        print("change in AUPRC at the strongest level (affected predictions, mean of tasks):")
        print(summ.round(3).to_string())
    for m in METRICS:
        plot_pages(res, m, experiments, out / f"robustness_{m}_{tag}.png", groups)
    if hist:
        plot_histograms(hist, hist_variable, out / f"spikes_histogram_{tag}.png")


# --- command line ------------------------------------------------------------------------
def main(argv=None) -> None:
    warnings.filterwarnings("ignore", category=UserWarning)
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True, help="data/processed/<name>")
    p.add_argument("--results", type=Path, nargs="+", required=True,
                   help="results folder(s) of src.models.train with the trained models")
    p.add_argument("--models", nargs="+", default=None, help="default: every model found")
    p.add_argument("--tasks", nargs="+", default=None)
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--config", type=Path, default=DEFAULT_ROBUSTNESS_CONFIG,
                   help="experiments file (default configs/robustness.yaml)")
    p.add_argument("--experiments", nargs="+", default=None,
                   help="experiment or group names in the experiments file (basic, clinical, "
                        "all; default: its `run` list)")
    p.add_argument("--filter", action="store_true",
                   help="also score the `filterable` experiments after a plausibility filter")
    p.add_argument("--spike-fracs", nargs="+", type=float, default=None,
                   help="fractions for spike_frac (0 is always added)")
    p.add_argument("--seeds", type=int, default=1, help="corruption draws per level")
    p.add_argument("--bootstrap", type=int, default=200)
    p.add_argument("--max-patients", type=int, default=None,
                   help="random subset of the split's patients (quick trial)")
    p.add_argument("--hist-variable", default="heart_rate")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tag", default="")
    p.add_argument("--out", type=Path, default=None, help="default: <first results>/robustness")
    a = p.parse_args(argv)
    t0 = time.time()

    known = load_experiments(a.config)
    chosen = resolve_experiments(a.experiments, known, load_groups(a.config)) \
        if a.experiments else default_experiments(a.config)
    experiments = {k: dict(known[k]) for k in chosen}
    if a.spike_fracs and "spike_frac" in experiments:
        experiments["spike_frac"]["levels"] = [0] + sorted(f for f in a.spike_fracs if f > 0)

    clock = admission_clock(a.data)
    for e in [e for e, s in experiments.items() if "clock" in takes(s["corruption"])]:
        if not clock:
            print(f"{e} skipped: stays.parquet with intime not found in --data")
            experiments.pop(e)

    ds = Dataset(a.data)
    tasks = a.tasks or ds.cfg.label_columns
    panel = Panel(ds, load_bundles(a.results, tasks, a.models), tasks, a.split,
                  a.max_patients, a.seed, clock)
    print(f"models: {', '.join(panel.models)} | tasks: {', '.join(tasks)} | "
          f"{len(panel.feats)} feature set(s) | split: {a.split} | experiments: "
          f"{', '.join(experiments)}{' | with plausibility filter' if a.filter else ''}",
          flush=True)
    print(f"{len(panel.stays)} stays, {panel.rows[tasks[0]]['subject_id'].nunique()} patients, "
          f"{len(panel.keys)} prediction times; {len(panel.values)} value variables can be "
          "corrupted", flush=True)

    res, clean, checks, hist = run_experiments(panel, experiments, a.seeds, a.bootstrap, a.seed,
                                               a.hist_variable, a.filter)
    worst_saved = None if a.max_patients else gap_to_saved_metrics(clean, a.results, a.split)
    sanity_checks(res, checks, worst_saved)
    out = a.out or Path(a.results[0]) / "robustness"
    save_outputs(out, a.split + (f"_{a.tag}" if a.tag else ""), res, clean, checks, hist,
                 experiments, a.hist_variable,
                 [g for k, g in load_groups(a.config).items() if k != "all"])
    print(f"done in {(time.time() - t0) / 60:.1f} min -> {out}")


if __name__ == "__main__":
    main()
