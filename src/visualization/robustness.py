"""Figures of src.evaluation.robustness: change in a metric per corruption level, and the
histogram sanity check of the spikes. Used by src.evaluation.robustness and seeds. Models
scored after the plausibility filter ("<model>+filter") are drawn as dashed lines in the
colour of their model."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.corruption.corruptions import FILTERED
from src.models.registry import display_order
from src.visualization.style import (INK, INK2, MUTED, SERIES, model_colour, model_label,
                                     new_figure, save_figure, style_axes)


PAGE = 5  # experiments per figure


def _base(key: str) -> str:
    return key[:-len(FILTERED)] if key.endswith(FILTERED) else key


def _ordered(keys) -> list:
    """Models in display order, each followed by its filtered variant."""
    bases = display_order(dict.fromkeys(_base(k) for k in keys))
    return [k for b in bases for k in (b, b + FILTERED) if k in set(keys)]


def _label(key: str) -> str:
    if key.endswith(FILTERED):
        return f"{model_label(_base(key), short=False)} + plausibility filter"
    return model_label(key, short=False)


def plot_robustness(res: pd.DataFrame, metric: str, experiments: dict, path: Path,
                    title: str = None) -> Path:
    """One row per task, one column per experiment: change in `metric` on the affected
    predictions, with the paired bootstrap interval."""
    keys = _ordered(res["model"].unique())
    tasks, exps = list(dict.fromkeys(res["task"])), list(experiments)
    fig, axes = new_figure(len(tasks), len(exps), (max(4 * len(exps), 11), 2.8 * len(tasks)),
                           sharey="row")
    for i, task in enumerate(tasks):
        for j, exp in enumerate(exps):
            ax = axes[i, j]
            style_axes(ax, experiments[exp].get("title", exp) if i == 0 else None, grid_axis=None)
            ax.axhline(0, color=MUTED, lw=1)
            for key in keys:
                sel = (res.task == task) & (res.experiment == exp) & (res.model == key)
                d = res[sel & (((res.level == 0) & (res.rows == "all")) |
                               ((res.level != 0) & (res.rows == "affected")))].sort_values("level")
                if d.empty:
                    continue
                col, x = model_colour(_base(key)), d["level"].to_numpy()
                dashed = key.endswith(FILTERED)
                if not dashed:
                    ax.fill_between(x, d[f"{metric}_delta_lo"], d[f"{metric}_delta_hi"],
                                    color=col, alpha=0.15, lw=0)
                ax.plot(x, d[f"{metric}_delta"], color=col, lw=2, marker="o", ms=5,
                        ls="--" if dashed else "-", mfc="white" if dashed else col,
                        label=_label(key))
            hit = res[(res.task == task) & (res.experiment == exp) & (res.level != 0)
                      & (res.rows == "affected")]
            if len(hit) and hit[f"{metric}_delta"].isna().all():
                why = "no event among the affected predictions" if (hit["n_events"] == 0).all() \
                    else "not computable (see robustness csv)"
                ax.text(0.5, 0.2, why, transform=ax.transAxes, ha="center", fontsize=9, color=INK2)
            ax.set_xticks(experiments[exp]["levels"])
            if j == 0:
                ax.set_ylabel(f"{task}\nchange in {metric.upper()}", fontsize=9, color=INK)
    handles, names = [], []
    for ax in axes.ravel():  # every panel: filtered lines only exist in some
        for h, n in zip(*ax.get_legend_handles_labels()):
            if n not in names:
                handles.append(h)
                names.append(n)
    fig.legend(handles, names, loc="lower center", ncol=min(len(names), 3), frameon=False,
               fontsize=9, labelcolor=INK2)
    fig.tight_layout(rect=(0, 0.04 + 0.025 * ((len(names) - 1) // 3), 1, 0.95))
    return save_figure(fig, path, title or (
        f"Change in {metric.upper()} vs clean data (affected predictions; 95 % paired patient "
        f"bootstrap; {int(res['n_draws'].max())} draw(s) per level)"), dpi=200)


def plot_pages(res: pd.DataFrame, metric: str, experiments: dict, path: Path,
               groups=()) -> list:
    """One figure per page of at most PAGE experiments. Each group of `groups` (lists of
    experiment names, e.g. basic and clinical) gets its own pages; experiments in no group come
    last. A single page is saved at `path`, several as <stem>_p1, _p2, ..."""
    names, pages, seen = list(experiments), [], set()
    for group in [list(g) for g in groups] + [list(experiments)]:
        part = [e for e in names if e in group and e not in seen]
        seen.update(part)
        pages += [part[i:i + PAGE] for i in range(0, len(part), PAGE)]
    out = []
    for i, page in enumerate(pages, 1):
        f = path if len(pages) == 1 else path.with_name(f"{path.stem}_p{i}{path.suffix}")
        out.append(plot_robustness(res[res.experiment.isin(page)], metric,
                                   {e: experiments[e] for e in page}, f))
    return out


def plot_histograms(samples: list, variable: str, path: Path) -> Path:
    """[(title, clean values, corrupted values)]: the spikes must show as new tails."""
    fig, axes = new_figure(1, len(samples), (4 * len(samples), 3))
    for ax, (title, clean, corr) in zip(axes[0], samples):
        style_axes(ax, title, grid_axis=None)
        lo, hi = np.nanmin(np.r_[clean, corr]), np.nanmax(np.r_[clean, corr])
        bins = np.linspace(lo, hi, 80)
        ax.hist(clean, bins=bins, color=MUTED, alpha=0.6, label="clean")
        ax.hist(corr, bins=bins, histtype="step", color=SERIES[1], lw=1.5, label="corrupted")
        ax.set_yscale("log")
        ax.set_xlabel(variable, fontsize=9, color=INK2)
    axes[0, 0].legend(frameon=False, fontsize=8)
    axes[0, 0].set_ylabel("hours (log scale)", fontsize=9, color=INK2)
    fig.tight_layout()
    return save_figure(fig, path, f"Sanity check: {variable} before and after spikes", dpi=150)
