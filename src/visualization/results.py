"""Result figures of one run (aggregates only, no single patient is shown).

    python -m src.visualization.results --data data/processed/full --results data/results/full \
        [--compare data/results/full_no_outcome/compare_vs_full_val.csv ...] [--split val]

Writes to data/figures/results/<run name>/ (git-ignored; aggregate figures, but check cell
sizes before sharing outside the team):
  cohort_flow.png         ICU stays left after each cohort rule
  metrics_forest.png      AUROC / AUPRC / Brier with 95 % CI per task and model
  roc_pr_curves.png       ROC and precision-recall curves per task
  calibration.png         predicted vs observed risk + distribution of predictions
  compare_<name>.png      paired differences between two runs (one per --compare file)
Curves and calibration use the row weights of the run (w), like the metrics.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

INK, INK2, MUTED = "#0b0b0b", "#52514e", "#8a8984"
GRID, AXIS, SURFACE = "#e1e0d9", "#c3c2b7", "#fcfcfb"
MODELS = {"lr": ("Logistic regression", "#2a78d6"), "lightgbm": ("LightGBM", "#eb6834"),
          "ebm": ("EBM", "#1baf7a")}  # categorical slots 1-3: validated for every pair
STEP_LABELS = {"all stays": "all ICU stays", "age": "aged 18 or over",
               "ICU stay longer than first prediction hour": "ICU stay longer than 4 h",
               "first ICU stay only": "first ICU stay only",
               "excluded care units": "not in an excluded care unit",
               "on vasopressors at admission": "not on vasopressors before hour 4"}
SPLIT_LABELS = {"val": "validation", "test": "test"}
METRIC_LABELS = {"auroc": "AUROC", "auprc": "AUPRC", "brier": "Brier score (lower is better)"}
EVENT_LABELS = {"vaso": "Vasopressor start", "mortality": "Death"}


def task_label(task: str) -> str:
    name, h = task.rsplit("_", 1)
    return f"{EVENT_LABELS.get(name, name)} within {h[:-1]} h"


def model_label(m: str) -> str:
    return MODELS.get(m, (m, MUTED))[0]


def model_colour(m: str) -> str:
    return MODELS.get(m, (m, MUTED))[1]


def _style(ax, title=None, grid_axis="y"):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=8, length=0)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title, loc="left", fontsize=10, color=INK, fontweight="bold", pad=6)


def _figure(nrows, ncols, size, **kw):
    fig, axes = plt.subplots(nrows, ncols, figsize=size, squeeze=False, **kw)
    fig.patch.set_facecolor(SURFACE)
    return fig, axes


def _save(fig, path: Path, title: str, note: str = None) -> Path:
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, color=INK, fontweight="bold")
    if note:
        fig.text(0.01, -0.01, note, ha="left", va="top", fontsize=7.5, color=INK2, wrap=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    return path


def _model_legend(models, extra=()):
    h = [Line2D([], [], color=model_colour(m), marker="o", linestyle="-", linewidth=2,
                markersize=6, label=model_label(m)) for m in models]
    return h + list(extra)


# ---------------------------------------------------------------- 1. cohort flow
def cohort_flow(data: Path, out: Path) -> Path:
    steps = pd.read_csv(data / "cohort_steps.csv")
    stays = pd.read_parquet(data / "stays.parquet", columns=["stay_id", "subject_id"])
    labels = pd.read_parquet(data / "labels.parquet")
    fig, axes = _figure(1, 1, (9, 0.55 * len(steps) + 1.2))
    ax = axes[0, 0]
    _style(ax, grid_axis="x")
    y = np.arange(len(steps))[::-1]
    n = steps["stays"].to_numpy()
    ax.barh(y, n, height=0.55, color=MODELS["lr"][1], edgecolor=SURFACE, linewidth=2)
    for i, (yi, v) in enumerate(zip(y, n)):
        txt = f"{v:,}" + (f"   ({n[i - 1] - v:,} removed)" if i else "")
        ax.text(v + n.max() * 0.01, yi, txt, va="center", fontsize=8.5, color=INK2)
    ax.set_yticks(y)
    ax.set_yticklabels([STEP_LABELS.get(s, s) if i == 0 else f"then: {STEP_LABELS.get(s, s)}"
                        for i, s in enumerate(steps["step"])], fontsize=9, color=INK)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_xlim(0, n.max() * 1.2)
    ax.set_xlabel("ICU stays kept", fontsize=9, color=INK2)
    per_task = ", ".join(f"{task_label(c).lower()}: {int(labels[c].notna().sum()):,}"
                         for c in labels.columns if c not in ("stay_id", "pred_hour"))
    note = (f"Final cohort: {len(stays):,} stays of {stays.subject_id.nunique():,} patients. "
            f"Hourly prediction times at risk — {per_task}.")
    return _save(fig, out / "cohort_flow.png", "Cohort: ICU stays left after each rule", note)


# ---------------------------------------------------------------- forests (5 and 11)
def _ordered(d: pd.DataFrame) -> pd.DataFrame:
    """Tasks in file order, models in the fixed MODELS order (colour follows the model)."""
    tasks = {t: i for i, t in enumerate(dict.fromkeys(d["task"]))}
    models = {x: i for i, x in enumerate(MODELS)}
    key = d["task"].map(tasks) * 100 + d["model"].map(models).fillna(99)
    return d.assign(_k=key).sort_values("_k", kind="stable").drop(columns="_k").reset_index(drop=True)


def _forest(ax, d, value, lo, hi, hollow=None, zero=None, ref=None):
    """One row per (task, model), tasks separated by a gap. Returns y positions per task."""
    y, ticks, centres = 0.0, [], {}
    for task, g in d.groupby("task", sort=False):
        ys = []
        for _, r in g.iterrows():
            c = model_colour(r["model"])
            ax.plot([r[lo], r[hi]], [y, y], color=c, linewidth=2, solid_capstyle="round", zorder=3)
            ax.scatter([r[value]], [y], s=42, color=c, edgecolor=SURFACE, linewidth=1.5, zorder=4)
            if hollow and hollow in r and pd.notna(r[hollow]):
                ax.scatter([r[hollow]], [y], s=34, facecolor=SURFACE, edgecolor=c, linewidth=1.5,
                           zorder=4)
            ticks.append((y, model_label(r["model"])))
            ys.append(y)
            y -= 1
        if ref is not None and task in ref:
            ax.plot([ref[task]] * 2, [ys[0] + 0.4, ys[-1] - 0.4], color=MUTED, linestyle=":",
                    linewidth=1.2, zorder=2)
        centres[task] = (ys[0], ys[-1])
        y -= 0.8
    if zero is not None:
        ax.axvline(zero, color=INK2, linewidth=1, zorder=1)
    ax.set_yticks([t for t, _ in ticks])
    ax.set_yticklabels([lab for _, lab in ticks], fontsize=8, color=INK2)
    ax.set_ylim(y + 0.3, 0.8)
    return centres


def _task_headers(fig, ax, centres):
    for task, (top, _) in centres.items():
        ax.annotate(task_label(task), xy=(0, top + 0.75), xycoords=("axes fraction", "data"),
                    xytext=(-4, 0), textcoords="offset points", ha="right", fontsize=8.5,
                    color=INK, fontweight="bold", annotation_clip=False)


def metrics_forest(results: Path, out: Path, split: str = "val") -> Path:
    m = pd.read_csv(results / "metrics.csv")
    m = m[m["split"] == split]
    order = [x for x in MODELS if x in set(m["model"])] + sorted(set(m["model"]) - set(MODELS))
    m = _ordered(m)
    weighted = "auroc_unweighted" in m
    fig, axes = _figure(1, 3, (13, 0.42 * (len(m) + m.task.nunique()) + 1.6), sharey=True)
    ref = (m.groupby("task")["event_rate_weighted" if "event_rate_weighted" in m else "event_rate"]
           .first().to_dict())
    for ax, metric in zip(axes[0], ["auroc", "auprc", "brier"]):
        _style(ax, METRIC_LABELS[metric], grid_axis="x")
        centres = _forest(ax, m, metric, f"{metric}_lo", f"{metric}_hi",
                          hollow=f"{metric}_unweighted" if weighted else None,
                          ref=ref if metric == "auprc" else None)
    _task_headers(fig, axes[0, 0], centres)
    extra = [Line2D([], [], color=MUTED, linestyle=":", label="event rate (AUPRC of a random model)")]
    if weighted:
        extra = [Line2D([], [], marker="o", color=INK2, linestyle="none", label="each stay counts equally"),
                 Line2D([], [], marker="o", markerfacecolor=SURFACE, color=INK2, linestyle="none",
                        label="each hour counts equally (no CI)")] + extra
    fig.legend(handles=_model_legend(order, extra), loc="upper left", bbox_to_anchor=(0.01, 0.975),
               ncol=6, fontsize=8, frameon=False, labelcolor=INK2)
    fig.subplots_adjust(top=0.89, wspace=0.08)
    return _save(fig, out / "metrics_forest.png",
                 f"Model performance on {SPLIT_LABELS[split]} patients (95 % CI, patient-level bootstrap)",
                 f"Run: {results.name}. Lines: 95 % CI. Weighting: {m['weighting'].iloc[0] if 'weighting' in m else 'none'}.")


# ---------------------------------------------------------------- 6. ROC / PR
def _predictions(results: Path, split: str):
    for f in sorted(results.glob(f"*/*/predictions_{split}.parquet")):
        yield f.parent.parent.name, f.parent.name, f


def roc_pr_curves(results: Path, out: Path, split: str = "val") -> Path:
    files = list(_predictions(results, split))
    tasks = list(dict.fromkeys(t for t, _, _ in files))
    fig, axes = _figure(len(tasks), 2, (10, 3.6 * len(tasks)))
    grid = np.linspace(0, 1, 501)
    for i, task in enumerate(tasks):
        ax_roc, ax_pr = axes[i]
        _style(ax_roc, f"{task_label(task)} — ROC", grid_axis="both")
        _style(ax_pr, f"{task_label(task)} — precision-recall", grid_axis="both")
        ax_roc.plot([0, 1], [0, 1], color=MUTED, linestyle=":", linewidth=1.2)
        rate = None
        models = [m for t, m, _ in files if t == task]
        for m in [x for x in MODELS if x in models] + [x for x in models if x not in MODELS]:
            d = pd.read_parquet(results / task / m / f"predictions_{split}.parquet")
            w = d["w"].to_numpy() if "w" in d else None
            fpr, tpr, _ = roc_curve(d["y"], d["p"], sample_weight=w)
            prec, rec, _ = precision_recall_curve(d["y"], d["p"], sample_weight=w)
            c = model_colour(m)
            ax_roc.plot(grid, np.interp(grid, fpr, tpr), color=c, linewidth=2, label=model_label(m))
            # recall is decreasing: interpolate on the reversed arrays
            ax_pr.plot(grid, np.interp(grid, rec[::-1], prec[::-1]), color=c, linewidth=2,
                       label=model_label(m))
            ww = np.ones(len(d)) if w is None else w
            rate = float((ww * d["y"]).sum() / ww.sum())
        if rate is not None:
            ax_pr.axhline(rate, color=MUTED, linestyle=":", linewidth=1.2)
            ax_pr.annotate(f"event rate {rate:.3f}", (0.01, rate), xytext=(2, 4),
                           textcoords="offset points", ha="left", fontsize=7.5, color=INK2)
        for ax, (xl, yl) in ((ax_roc, ("false positive rate", "true positive rate")),
                             (ax_pr, ("recall (sensitivity)", "precision (PPV)"))):
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1.01)
            ax.set_xlabel(xl, fontsize=8, color=INK2)
            ax.set_ylabel(yl, fontsize=8, color=INK2)
            ax.set_aspect("equal" if ax is ax_roc else "auto")
        if i == 0:
            ax_roc.legend(loc="lower right", fontsize=8, frameon=False, labelcolor=INK2)
    fig.subplots_adjust(hspace=0.45, wspace=0.25, top=0.93)
    return _save(fig, out / "roc_pr_curves.png", f"ROC and precision-recall curves ({SPLIT_LABELS[split]} patients)",
                 f"Run: {results.name}. Rows weighted like the metrics (weighting: none = every hour counts once). AUROC/AUPRC values with CIs: metrics_forest.png.")


# ---------------------------------------------------------------- 7. calibration
CAL_EDGES = np.geomspace(1e-4, 1, 21)   # log-spaced risk bins: most predictions are below 5 %
CAL_MIN_ROWS = 200                       # bins with fewer prediction times are not drawn


def calibration_bins(y, p, w=None, edges=CAL_EDGES, min_rows=CAL_MIN_ROWS) -> pd.DataFrame:
    """Weighted mean predicted vs observed risk per bin of predicted risk, with a 95 % interval
    of the observed rate (normal approximation, on rows; patients are correlated, so it is
    a lower bound on the uncertainty)."""
    d = pd.DataFrame({"y": np.asarray(y, float), "p": np.asarray(p, float),
                      "w": 1.0 if w is None else np.asarray(w, float)})
    d["bin"] = np.clip(np.digitize(d["p"].clip(lower=edges[0]), edges) - 1, 0, len(edges) - 2)
    d["wy"], d["wp"] = d["w"] * d["y"], d["w"] * d["p"]
    g = d.groupby("bin").agg(wy=("wy", "sum"), wp=("wp", "sum"), w=("w", "sum"), rows=("y", "size"))
    g = g[g["rows"] >= min_rows]
    obs, pred = g["wy"] / g["w"], g["wp"] / g["w"]
    se = np.sqrt(obs * (1 - obs) / g["rows"])
    return pd.DataFrame({"predicted": pred, "observed": obs, "lo": (obs - 1.96 * se).clip(lower=0),
                         "hi": obs + 1.96 * se, "rows": g["rows"]}).reset_index()


def calibration(results: Path, out: Path, split: str = "val") -> Path:
    files = list(_predictions(results, split))
    tasks = list(dict.fromkeys(t for t, _, _ in files))
    fig, axes = _figure(2, len(tasks), (4.4 * len(tasks), 6.6),
                        gridspec_kw={"height_ratios": [3, 1], "hspace": 0.12})
    lo_lim, hi_lim = 2e-4, 1.0
    for j, task in enumerate(tasks):
        ax, axh = axes[0, j], axes[1, j]
        _style(ax, task_label(task), grid_axis="both")
        _style(axh, grid_axis="y")
        ax.plot([lo_lim, hi_lim], [lo_lim, hi_lim], color=MUTED, linestyle=":", linewidth=1.2, zorder=1)
        models = [m for t, m, _ in files if t == task]
        for m in [x for x in MODELS if x in models] + [x for x in models if x not in MODELS]:
            d = pd.read_parquet(results / task / m / f"predictions_{split}.parquet")
            w = d["w"].to_numpy() if "w" in d else None
            b = calibration_bins(d["y"], d["p"], w)
            b = b[b["observed"] > 0]  # log axis: bins without events cannot be drawn
            c = model_colour(m)
            ax.vlines(b["predicted"], b["lo"].clip(lower=lo_lim), b["hi"], color=c, linewidth=1.2,
                      alpha=0.6, zorder=2)
            ax.plot(b["predicted"], b["observed"], color=c, linewidth=2, zorder=3)
            ax.scatter(b["predicted"], b["observed"], s=34, color=c, edgecolor=SURFACE,
                       linewidth=1.5, zorder=4)
            axh.hist(d["p"].clip(lo_lim, hi_lim), bins=np.geomspace(lo_lim, hi_lim, 50), weights=w,
                     histtype="step", color=c, linewidth=1.5,
                     density=False)
            mean_obs = float(np.average(d["y"], weights=w))
            mean_pred = float(np.average(d["p"], weights=w))
            if m == "lightgbm" or len(models) == 1:
                ax.text(0.03, 0.97, f"event rate {mean_obs:.4f}\nLightGBM mean prediction {mean_pred:.4f}",
                        transform=ax.transAxes, va="top", fontsize=7.5, color=INK2)
        for a_ in (ax, axh):
            a_.set_xscale("log")
            a_.set_xlim(lo_lim, hi_lim)
        ax.set_yscale("log")
        ax.set_ylim(lo_lim, hi_lim)
        ax.set_aspect("equal")
        ax.tick_params(labelbottom=False)
        ax.set_ylabel("observed event rate" if j == 0 else "", fontsize=8, color=INK2)
        axh.set_yticks([])
        axh.set_xlabel("predicted risk (log scale)", fontsize=8, color=INK2)
        if j == 0:
            axh.set_ylabel("number of\npredictions", fontsize=8, color=INK2)
    fig.legend(handles=_model_legend([m for m in MODELS if m in {m for _, m, _ in files}],
                                     [Line2D([], [], color=MUTED, linestyle=":", label="perfect calibration")]),
               loc="upper left", bbox_to_anchor=(0.01, 0.96), ncol=4, fontsize=8, frameon=False,
               labelcolor=INK2)
    fig.subplots_adjust(top=0.86)
    return _save(fig, out / "calibration.png", f"Calibration ({SPLIT_LABELS[split]} patients)",
                 f"Run: {results.name}. Log-log axes. Each dot: prediction times in one bin of predicted "
                 f"risk (bins with < {CAL_MIN_ROWS} rows or no event are not drawn); vertical lines: "
                 "95 % interval of the observed rate (rows treated as independent, so too narrow). "
                 "Bottom: how many predictions fall at each risk level.")


# ---------------------------------------------------------------- 11. run comparison
def compare_forest(compare_csv: Path, out: Path) -> Path:
    d = pd.read_csv(compare_csv)
    other = compare_csv.parent.name
    base = compare_csv.stem.replace("compare_vs_", "").rsplit("_", 1)[0]
    split = d["split"].iloc[0] if "split" in d else "val"
    d = _ordered(d)
    fig, axes = _figure(1, 3, (13, 0.42 * (len(d) + d.task.nunique()) + 1.8), sharey=True)
    for ax, metric in zip(axes[0], ["auroc", "auprc", "brier"]):
        better = "> 0" if metric != "brier" else "< 0"
        _style(ax, f"Δ {METRIC_LABELS[metric].split(' (')[0]}  ({better}: 2nd run better)", grid_axis="x")
        centres = _forest(ax, d, f"{metric}_diff", f"{metric}_diff_lo", f"{metric}_diff_hi", zero=0)
        ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(5))
    _task_headers(fig, axes[0, 0], centres)
    fig.legend(handles=_model_legend([m for m in MODELS if m in set(d["model"])]), loc="upper left",
               bbox_to_anchor=(0.01, 0.97), ncol=3, fontsize=8, frameon=False, labelcolor=INK2)
    fig.subplots_adjust(top=0.87, wspace=0.08)
    return _save(fig, out / f"compare_{other}_vs_{base}.png",
                 f"2nd run minus 1st run ({other} − {base}): paired difference on the same {SPLIT_LABELS.get(split, split)} patients",
                 "Lines: 95 % CI of the difference (same patient resamples for both runs). "
                 "A CI crossing 0 = no clear difference.")


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--data", type=Path, required=True, help="data/processed/<name>")
    a.add_argument("--results", type=Path, required=True, help="data/results/<name>")
    a.add_argument("--compare", type=Path, action="append", default=[], help="compare_vs_*.csv")
    a.add_argument("--split", default="val", choices=["val", "test"])
    a.add_argument("--out", type=Path, default=None)
    a = a.parse_args()
    out = a.out or Path("data/figures/results") / a.results.name
    paths = [cohort_flow(a.data, out), metrics_forest(a.results, out, a.split),
             roc_pr_curves(a.results, out, a.split), calibration(a.results, out, a.split)]
    paths += [compare_forest(c, out) for c in a.compare]
    for p in paths:
        print("wrote", p)


if __name__ == "__main__":
    main()
