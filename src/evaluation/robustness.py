"""Robustness curves: models trained on clean data, scored on corrupted data.

    python -m src.evaluation.robustness --data data/processed/full --results data/results/full
        [--results data/results/full_imputation] [--split val] [--seeds 1] [--bootstrap 200]
        [--experiments basic | clinical | all | <names>] [--filter]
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

--filter adds, for every scenario that changes values, the same models after a plausibility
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
at the strongest level, mean of the tasks) for slides. Aggregate outputs only.
"""
from __future__ import annotations

import argparse
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.corruption.corruptions import apply, fit_scales, plausibility_filter
from src.evaluation.metrics import _Ranked, bootstrap_weights
from src.models.train import Dataset

METRICS = ("auroc", "auprc")
# variables: "values" = measured values (no flags); "values_manual_labs" = the values among
# manual entries and labs; a list = those variables; None = the corruption's own default.
EXPERIMENTS = {
    # basic
    "random_missing": {"corruption": "random_missing", "param": "frac",
                       "levels": [0, 0.25, 0.5, 0.75], "extra": {}, "variables": "values",
                       "check_share": True, "title": "Random missing (fraction removed)"},
    "monitor_gap": {"corruption": "block_missing", "param": "hours",
                    "levels": [0, 1, 3, 6, 12], "extra": {}, "title": "Monitor gap (hours)"},
    "spike_size": {"corruption": "spikes", "param": "magnitude", "levels": [0, 3, 5, 10],
                   "extra": {"frac": 0.05}, "variables": "values", "scales": True,
                   "check_share": True, "filterable": True,
                   "title": "Spikes in 5 % of values (SDs)"},
    "spike_frac": {"corruption": "spikes", "param": "frac", "levels": [0, 0.05, 0.2, 0.5],
                   "extra": {"magnitude": 5}, "variables": "values", "scales": True,
                   "check_share": True, "filterable": True,
                   "title": "Spikes of 5 SD (fraction of values)"},
    # clinical
    "probe_off": {"corruption": "sensor_detach", "param": "hours", "levels": [0, 1, 3, 6],
                  "extra": {"mode": "floor"}, "variables": ["spo2"], "filterable": True,
                  "title": "SpO2 probe off (hours)"},
    "art_flush": {"corruption": "arterial_artifact", "param": "frac_stays",
                  "levels": [0, 0.25, 0.5, 1.0], "extra": {"kind": "flush", "hours": 1},
                  "filterable": True, "title": "Arterial line flush, 1 h (share of stays)"},
    "bp_offset": {"corruption": "arterial_artifact", "param": "offset",
                  "levels": [0, 10, 20, 30], "extra": {"kind": "offset", "hours": 6},
                  "filterable": True, "title": "Transducer offset, 6 h (mmHg)"},
    "interference": {"corruption": "electrical_interference", "param": "magnitude",
                     "levels": [0, 3, 5, 10], "extra": {"hours": 1}, "scales": True,
                     "filterable": True, "title": "Electrical interference, 1 h (SDs)"},
    "lab_gap": {"corruption": "lab_gap", "param": "hours", "levels": [0, 12, 24, 48],
                "extra": {}, "title": "No lab results (hours)"},
    "lab_delay": {"corruption": "delayed_labs", "param": "hours", "levels": [0, 2, 4, 8],
                  "extra": {"frac": 1.0}, "title": "Lab results arrive late (hours)"},
    "night_sparse": {"corruption": "night_missing", "param": "frac",
                     "levels": [0, 0.25, 0.5, 0.75], "extra": {}, "variables": "values",
                     "clock": True, "title": "Fewer measurements 0-6 h (fraction)"},
    "entry_error": {"corruption": "entry_error", "param": "frac", "levels": [0, 0.01, 0.05, 0.1],
                    "extra": {"kind": "decimal"}, "variables": "values_manual_labs",
                    "filterable": True, "title": "Decimal point errors (fraction)"},
    "unit_error": {"corruption": "unit_error", "param": "frac_stays",
                   "levels": [0, 0.1, 0.25, 0.5], "extra": {"variable": "temperature"},
                   "filterable": True, "title": "Temperature in F (share of stays)"},
}
GROUPS = {"basic": ["random_missing", "monitor_gap", "spike_size", "spike_frac"],
          "clinical": ["probe_off", "art_flush", "bp_offset", "interference", "lab_gap",
                       "lab_delay", "night_sparse", "entry_error", "unit_error"]}
GROUPS["all"] = GROUPS["basic"] + GROUPS["clinical"]
LABELS = {"lr": "Logistic regression (median + flags)", "lightgbm": "LightGBM (native missing)",
          "ebm": "EBM", "lr_median": "Logistic regression (median, no flags)",
          "lr_normal": "Logistic regression (normal values + flags)",
          "lightgbm_median": "LightGBM (median)",
          "lr_iterative": "Logistic regression (iterative imputation + flags)",
          "lr_masked": "Logistic regression (trained with masked values)",
          "lightgbm_masked": "LightGBM (trained with masked values)"}
FILTER = "+filter"
# fixed colour per model, never by rank (validated categorical palette, light mode)
COLORS = {"lr": "#257de0", "lightgbm": "#f47230", "ebm": "#00b894", "lr_median": "#f2a600",
          "lr_normal": "#ee7fac", "lightgbm_median": "#008a17"}
OTHER_COLORS = ["#6a4ce2", "#8a8a8a", "#191919"]
PAGE = 5  # experiments per figure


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


def resolve_experiments(names: list) -> list:
    out = []
    for n in names:
        for e in GROUPS.get(n, [n]):
            if e not in EXPERIMENTS:
                raise SystemExit(f"unknown experiment {e}; choose from {list(EXPERIMENTS)} "
                                 f"or the groups {list(GROUPS)}")
            if e not in out:
                out.append(e)
    return out


def admission_clock(data: Path) -> dict:
    """stay_id -> clock hour of ICU admission (from stays.parquet), or {} if unknown."""
    f = Path(data) / "stays.parquet"
    if not f.exists():
        return {}
    st = pd.read_parquet(f, columns=["stay_id", "intime"])
    t = pd.to_datetime(st["intime"])
    return dict(zip(st["stay_id"], t.dt.hour + t.dt.minute / 60))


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
    r0, r1 = _Ranked(y, p0), _Ranked(y, p1)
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


# --- figures -----------------------------------------------------------------------------
def _color(key: str, others: dict) -> str:
    key = key[:-len(FILTER)] if key.endswith(FILTER) else key
    base = key.split("/")[-1]
    if base in COLORS and key == base:
        return COLORS[base]
    return others.setdefault(key, OTHER_COLORS[min(len(others), len(OTHER_COLORS) - 1)])


def _label(key: str) -> str:
    if key.endswith(FILTER):
        k = key[:-len(FILTER)]
        return f"{LABELS.get(k, k)} + plausibility filter"
    return LABELS.get(key, key)


def plot(res: pd.DataFrame, metric: str, experiments: dict, path: Path,
         title: str = None) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    order = list(COLORS)

    def sort_key(k):
        b = k[:-len(FILTER)] if k.endswith(FILTER) else k
        return (order.index(b) if b in order else 99, b, k.endswith(FILTER))
    keys = sorted(res["model"].unique(), key=sort_key)
    others: dict = {}
    tasks, exps = list(dict.fromkeys(res["task"])), list(experiments)
    fig, axes = plt.subplots(len(tasks), len(exps), figsize=(max(4 * len(exps), 11),
                                                              2.8 * len(tasks)),
                             sharey="row", squeeze=False)
    for i, task in enumerate(tasks):
        for j, exp in enumerate(exps):
            ax = axes[i, j]
            ax.axhline(0, color="#999999", lw=1)
            for key in keys:
                sel = (res.task == task) & (res.experiment == exp) & (res.model == key)
                d = res[sel & (((res.level == 0) & (res.rows == "all")) |
                               ((res.level != 0) & (res.rows == "affected")))].sort_values("level")
                if d.empty:
                    continue
                col = _color(key, others)
                dashed = key.endswith(FILTER)
                x = d["level"].to_numpy()
                if not dashed:
                    ax.fill_between(x, d[f"{metric}_delta_lo"], d[f"{metric}_delta_hi"],
                                    color=col, alpha=0.15, lw=0)
                ax.plot(x, d[f"{metric}_delta"], color=col, lw=2, marker="o", ms=5,
                        ls="--" if dashed else "-", mfc="white" if dashed else col,
                        label=_label(key))
            ax.set_xticks(experiments[exp]["levels"])
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(colors="#666666", labelsize=9)
            if i == 0:
                ax.set_title(experiments[exp]["title"], fontsize=10, color="#191919")
            if j == 0:
                ax.set_ylabel(f"{task}\nchange in {metric.upper()}", fontsize=9, color="#191919")
    handles, names = [], []
    for ax in axes.ravel():  # legend from every panel (filtered lines only exist in some)
        for h, n in zip(*ax.get_legend_handles_labels()):
            if n not in names:
                handles.append(h)
                names.append(n)
    fig.legend(handles, names, loc="lower center", ncol=min(len(names), 3), frameon=False,
               fontsize=9)
    fig.suptitle(title or f"Change in {metric.upper()} vs clean data (affected predictions; 95 % "
                          f"paired patient bootstrap; {int(res['n_draws'].max())} draw(s) per level)",
                 fontsize=11, color="#191919")
    fig.tight_layout(rect=(0, 0.04 + 0.025 * ((len(names) - 1) // 3), 1, 1))
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def plot_pages(res: pd.DataFrame, metric: str, experiments: dict, path: Path) -> list:
    """One figure per group of at most PAGE experiments (basic and clinical kept apart)."""
    names = list(experiments)
    pages = []
    for group in (GROUPS["basic"], GROUPS["clinical"]):
        part = [e for e in names if e in group]
        pages += [part[i:i + PAGE] for i in range(0, len(part), PAGE)]
    pages = [p for p in pages if p]
    out = []
    for i, page in enumerate(pages, 1):
        f = path if len(pages) == 1 else path.with_name(f"{path.stem}_p{i}{path.suffix}")
        plot(res[res.experiment.isin(page)], metric, {e: experiments[e] for e in page}, f)
        out.append(f)
    return out


def plot_histograms(samples: list, variable: str, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(samples), figsize=(4 * len(samples), 3), squeeze=False)
    for ax, (title, clean, corr) in zip(axes[0], samples):
        lo, hi = np.nanmin(np.r_[clean, corr]), np.nanmax(np.r_[clean, corr])
        bins = np.linspace(lo, hi, 80)
        ax.hist(clean, bins=bins, color="#8a8a8a", alpha=0.6, label="clean")
        ax.hist(corr, bins=bins, histtype="step", color="#f47230", lw=1.5, label="corrupted")
        ax.set_yscale("log")
        ax.set_title(title, fontsize=10, color="#191919")
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors="#666666", labelsize=8)
        ax.set_xlabel(variable, fontsize=9, color="#666666")
    axes[0, 0].legend(frameon=False, fontsize=8)
    axes[0, 0].set_ylabel("hours (log scale)", fontsize=9, color="#666666")
    fig.suptitle(f"Sanity check: {variable} before and after spikes", fontsize=11,
                 color="#191919")
    fig.tight_layout()
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)


# --- main --------------------------------------------------------------------------------
def main(argv=None) -> None:
    warnings.filterwarnings("ignore", category=UserWarning)
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, required=True, help="data/processed/<name>")
    p.add_argument("--results", type=Path, nargs="+", required=True,
                   help="results folder(s) of src.models.train with the trained models")
    p.add_argument("--models", nargs="+", default=None, help="default: every model found")
    p.add_argument("--tasks", nargs="+", default=None)
    p.add_argument("--split", choices=["val", "test"], default="val")
    p.add_argument("--experiments", nargs="+", default=["basic"],
                   help=f"names or groups: {', '.join(GROUPS)} | {', '.join(EXPERIMENTS)}")
    p.add_argument("--filter", action="store_true",
                   help="also score every value-changing scenario after a plausibility filter")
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

    experiments = {k: dict(EXPERIMENTS[k]) for k in resolve_experiments(a.experiments)}
    if a.spike_fracs and "spike_frac" in experiments:
        experiments["spike_frac"]["levels"] = [0] + sorted(f for f in a.spike_fracs if f > 0)

    ds = Dataset(a.data)
    cfg = ds.cfg
    clock = admission_clock(a.data)
    if "night_sparse" in experiments and not clock:
        print("night_sparse skipped: stays.parquet with intime not found in --data")
        experiments.pop("night_sparse")
    tasks = a.tasks or cfg.label_columns
    bundles = load_bundles(a.results, tasks, a.models)
    keys_models = list(dict.fromkeys(k for _, k in bundles))
    feats = {}
    for b in bundles.values():
        feats.setdefault(featurizer_signature(b["featurizer"]), b["featurizer"])
    print(f"models: {', '.join(keys_models)} | tasks: {', '.join(tasks)} | "
          f"{len(feats)} feature set(s) | split: {a.split} | experiments: {', '.join(experiments)}"
          f"{' | with plausibility filter' if a.filter else ''}", flush=True)
    # history the features look at: everything since arrival unless full_history is off
    settings = [f.settings for f in feats.values()]
    window = None if any(s["full_history"] for s in settings) else \
        max(s["window_hours"] for s in settings)

    # --- rows of the split (optionally a random subset of patients) ----------------------
    rows = {t: ds.rows(t, a.split) for t in tasks}
    if a.max_patients:
        pats = np.unique(np.concatenate([r["subject_id"].to_numpy() for r in rows.values()]))
        if len(pats) > a.max_patients:
            keep = set(np.random.default_rng(a.seed).choice(pats, a.max_patients, replace=False))
            rows = {t: r[r["subject_id"].isin(keep)].reset_index(drop=True)
                    for t, r in rows.items()}
    keys = (pd.concat([r[["stay_id", "pred_hour"]] for r in rows.values()])
            .drop_duplicates().sort_values(["stay_id", "pred_hour"]).reset_index(drop=True))
    pos = {t: keys.reset_index().merge(r[["stay_id", "pred_hour"]], on=["stay_id", "pred_hour"],
                                       how="right")["index"].to_numpy() for t, r in rows.items()}
    stays = keys["stay_id"].unique()
    th = ds.hourly[ds.hourly["stay_id"].isin(stays)].sort_values(["stay_id", "hour"]) \
        .reset_index(drop=True)
    train_stays = ds.split.loc[ds.split["split"] == "train", "stay_id"]
    values = value_variables(cfg, th.columns)
    manual_labs = set(cfg.resolve(["manual_entries"])) | set(cfg.labs)
    var_sets = {"values": values, "values_manual_labs": [v for v in values if v in manual_labs]}
    scales = fit_scales(ds.hourly[ds.hourly["stay_id"].isin(train_stays)], variables=values,
                        cfg=cfg)
    print(f"{len(stays)} stays, {rows[tasks[0]]['subject_id'].nunique()} patients, "
          f"{len(keys)} prediction times; {len(values)} value variables can be corrupted",
          flush=True)

    sig_of = {bk: featurizer_signature(b["featurizer"]) for bk, b in bundles.items()}

    def predict(hourly, chunk: int = 200_000) -> dict:
        """Predictions of every model on every prediction time, in slices to save memory."""
        out = {bk: np.empty(len(keys)) for bk in bundles}
        for a0 in range(0, len(keys), chunk):
            ks = keys.iloc[a0:a0 + chunk]
            X = {sig: f(hourly, ds.static, ks) for sig, f in feats.items()}
            for bk, b in bundles.items():
                out[bk][a0:a0 + chunk] = b["model"].predict(X[sig_of[bk]])
        return {bk: out[bk][pos[bk[0]]] for bk in bundles}

    # --- clean ---------------------------------------------------------------------------
    p0 = predict(th)
    # with --filter, filtered models are compared with filtered clean data (on a dataset built
    # by build_dataset the filter removes nothing from clean data: checked below)
    p0f, removed_clean = p0, None
    if a.filter:
        th_f, removed_clean = plausibility_filter(th, cfg)
        p0f = p0 if removed_clean == 0 else predict(th_f)
    clean_rows = []
    for (t, k), pr in p0.items():
        r = _Ranked(rows[t]["y"].to_numpy(), pr)()
        clean_rows.append({"task": t, "model": k, "rows": len(pr), "auroc": r["auroc"],
                           "auprc": r["auprc"]})
    clean = pd.DataFrame(clean_rows)
    print("clean scores:")
    print(clean.round(3).to_string(index=False), flush=True)
    worst_saved = None
    if not a.max_patients:
        saved = []
        for folder in a.results:
            f = Path(folder) / "metrics.csv"
            if f.exists():
                saved.append(pd.read_csv(f))
        if saved:
            saved = pd.concat(saved)
            saved = saved[saved["split"] == a.split][["task", "model", "auroc"]]
            m = clean.merge(saved, on=["task", "model"], suffixes=("", "_saved"))
            if len(m):
                worst_saved = float((m["auroc"] - m["auroc_saved"]).abs().max())

    # --- corrupted -----------------------------------------------------------------------
    draws, checks, hist = {}, [], []

    def score(p1: dict, aff, exp, lev, seed, suffix="", base=None):
        base = p0 if base is None else base
        for (t, k), pr in p1.items():
            y = rows[t]["y"].to_numpy()
            g = rows[t]["subject_id"].to_numpy()
            a_t = aff[pos[t]]
            for rows_name, sel in (("all", np.ones(len(y), bool)), ("affected", a_t)):
                r = paired(y[sel], base[t, k][sel], pr[sel], g[sel], a.bootstrap, seed)
                draws.setdefault((exp, lev, t, k + suffix, rows_name), []).append(
                    (r, int(sel.sum()), int(y[sel].sum())))

    for exp, spec in experiments.items():
        for lev in spec["levels"]:
            for s in range(1 if lev == 0 else a.seeds):
                t1 = time.time()
                seed = a.seed + s
                kw = {spec["param"]: lev, **spec["extra"]}
                v = spec.get("variables")
                if v is not None:
                    kw["variables"] = var_sets[v] if isinstance(v, str) else list(v)
                if spec.get("scales"):
                    kw["scales"] = scales
                if spec.get("clock"):
                    kw["clock"] = clock
                res = apply(th, spec["corruption"], seed=seed, cfg=cfg, **kw)
                tcols = [c for c in res.mask.columns if c in values]
                observed = int(th[tcols].notna().to_numpy().sum())
                hit = int(res.mask[tcols].to_numpy().sum())
                target = kw.get("frac") if spec.get("check_share") else None
                p1 = predict(res.data)
                aff = affected_rows(res, keys, window)
                score(p1, aff, exp, lev, seed)
                removed = None
                if a.filter and spec.get("filterable"):
                    filtered, removed = plausibility_filter(res.data, cfg)
                    p1f = p1 if removed == 0 and removed_clean == 0 else predict(filtered)
                    score(p1f, aff, exp, lev, seed, FILTER, base=p0f)
                checks.append({"experiment": exp, "level": lev, "seed": seed,
                               "observed_values": observed, "values_hit": hit,
                               "share_hit": hit / max(observed, 1), "requested_share": target,
                               "removed_by_filter": removed})
                if (spec["corruption"] == "spikes" and lev != 0 and s == 0
                        and a.hist_variable in res.data and th[a.hist_variable].notna().any()):
                    hist.append((f"{spec['title'].split('(')[0].strip()}: {spec['param']}={lev}",
                                 th[a.hist_variable].dropna().to_numpy(),
                                 res.data[a.hist_variable].dropna().to_numpy()))
                share = f"cells changed = {hit / max(observed, 1):.1%} of observed values"
                if target is not None:
                    share += f" (requested {target:.0%})"
                if removed is not None:
                    share += f", filter removed {removed}"
                ref = next((k for k in ("lightgbm", "lr") if k in keys_models), keys_models[0])
                parts = []
                for t in tasks:
                    d = draws.get((exp, lev, t, ref, "all"), [(None,)])[-1][0]
                    parts.append(f"{t} {d['auroc'][1] - d['auroc'][0]:+.3f}" if d else f"{t} n/a")
                print(f"  {exp} {spec['param']}={lev} seed={seed}: {aff.mean():.0%} of predictions"
                      f" affected, {share}; {ref} change in AUROC: {', '.join(parts)} "
                      f"({time.time() - t1:.0f}s)", flush=True)

    # --- summary, sanity checks, files ---------------------------------------------------
    res = pd.DataFrame([{"experiment": exp, "corruption": experiments[exp]["corruption"],
                         "param": experiments[exp]["param"], "level": lev, "task": t, "model": k,
                         "rows": rn, "n_rows": ds_[0][1], "n_events": ds_[0][2],
                         **summarise([d[0] for d in ds_])}
                        for (exp, lev, t, k, rn), ds_ in draws.items()])
    zero = res[(res.level == 0) & (res.rows == "all")]
    worst = float(np.nanmax(np.abs(zero[[f"{m}_delta" for m in METRICS]].to_numpy()))) \
        if len(zero) else 0.0
    print(f"SANITY level 0 (no corruption): largest change = {worst:.2e} -> "
          f"{'OK' if worst < 1e-9 else 'PROBLEM: corrupting nothing changed the predictions'}")
    chk = pd.DataFrame(checks)
    fr = chk[chk.requested_share.notna() & (chk.level != 0)]
    if len(fr):
        gap = (fr.share_hit - fr.requested_share).abs()
        # allowed: 3 binomial SDs (random draw), at least 0.5 percentage point
        q = fr.requested_share.astype(float)
        tol = np.maximum(0.005, 3 * np.sqrt(q * (1 - q) / fr.observed_values.clip(lower=1)))
        print(f"SANITY share of values hit vs requested: largest gap {gap.max():.2%} -> "
              f"{'OK' if (gap <= tol).all() else 'CHECK'}")
    if removed_clean is not None:
        print(f"SANITY plausibility filter on clean data: {removed_clean} values removed -> "
              f"{'OK' if removed_clean == 0 else 'CHECK (clean data has out-of-range values; filtered models are compared with filtered clean data)'}")
    if worst_saved is not None:
        print(f"SANITY clean AUROC vs metrics.csv: largest gap {worst_saved:.1e} -> "
              f"{'OK' if worst_saved < 1e-6 else 'CHECK (models or data differ from training)'}")

    out = a.out or Path(a.results[0]) / "robustness"
    out.mkdir(parents=True, exist_ok=True)
    tag = a.split + (f"_{a.tag}" if a.tag else "")
    res.to_csv(out / f"robustness_{tag}.csv", index=False)
    clean.to_csv(out / f"clean_{tag}.csv", index=False)
    chk.to_csv(out / f"checks_{tag}.csv", index=False)
    summ = summary_table(res, experiments)
    if len(summ):
        summ.to_csv(out / f"summary_auprc_{tag}.csv")
        print("change in AUPRC at the strongest level (affected predictions, mean of tasks):")
        print(summ.round(3).to_string())
    for m in METRICS:
        plot_pages(res, m, experiments, out / f"robustness_{m}_{tag}.png")
    if hist:
        plot_histograms(hist, a.hist_variable, out / f"spikes_histogram_{tag}.png")
    print(f"done in {(time.time() - t0) / 60:.1f} min -> {out}")


if __name__ == "__main__":
    main()