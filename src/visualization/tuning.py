"""Figures of the tuning (src.models.tune) and of the learning curves of a training run.

    python -m src.visualization.tuning --tuning data/results/full_tuning \
        [--results data/results/full_final/seed0] [--out data/results/full_tuning/figures]

Skill = 1 - log loss / log loss of the event rate, on the tuning patients (higher is better).
Filled markers: within one bootstrap SE of the best; ringed: the chosen setting.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation.robustness import COLORS, LABELS, OTHER_COLORS
from src.visualization.results import INK, INK2, MUTED, SURFACE, _figure, _save, _style

LR, GBM, EBM = COLORS["lr"], COLORS["lightgbm"], COLORS["ebm"]
NOTE = ("Skill = 1 - log loss / log loss of the event rate, on the tuning patients (training "
        "patients kept out of fitting). Filled: within one bootstrap SE of the best. Ring: chosen.")


def _points(ax, x, d, colour):
    """Filled if within noise, hollow otherwise, ring on the chosen one."""
    inside = d["within_noise"].eq(True).to_numpy()
    y = d["skill"].to_numpy()
    ax.scatter(x[inside], y[inside], s=40, color=colour, edgecolor=SURFACE, linewidth=1.5, zorder=4)
    ax.scatter(x[~inside], y[~inside], s=34, facecolor=SURFACE, edgecolor=colour, linewidth=1.5,
               zorder=4)
    chosen = d["chosen"].eq(True).to_numpy()
    ax.scatter(x[chosen], y[chosen], s=150, facecolor="none", edgecolor=INK, linewidth=1.5, zorder=5)


def features(t: pd.DataFrame, out: Path) -> Path:
    win = sorted(t["window_hours"].unique())
    hold = sorted(t["lab_hold_hours"].unique())
    grid = t.pivot(index="window_hours", columns="lab_hold_hours", values="skill").loc[win, hold]
    fig, axes = _figure(1, 1, (1.3 * len(hold) + 2.4, 1.0 * len(win) + 1.4))
    ax = axes[0, 0]
    im = ax.imshow(grid.to_numpy(), cmap="Blues", aspect="auto")
    lo, hi = np.nanmin(grid.to_numpy()), np.nanmax(grid.to_numpy())
    for _, r in t.iterrows():
        i, j = win.index(r["window_hours"]), hold.index(r["lab_hold_hours"])
        dark = (r["skill"] - lo) / max(hi - lo, 1e-12) > 0.6
        mark = " *" if r["chosen"] else (" ≈" if r["within_noise"] else "")
        ax.text(j, i, f"{r['skill']:.4f}{mark}", ha="center", va="center", fontsize=8,
                color="white" if dark else INK, fontweight="bold" if r["chosen"] else "normal")
    ax.set_xticks(range(len(hold)), [f"{h} h" for h in hold])
    ax.set_yticks(range(len(win)), [f"{w} h" for w in win])
    ax.set_xlabel("lab hold", fontsize=8, color=INK2)
    ax.set_ylabel("history window", fontsize=8, color=INK2)
    ax.tick_params(colors=INK2, labelsize=8, length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
    cb.ax.tick_params(labelsize=7, colors=INK2, length=0)
    cb.outline.set_visible(False)
    return _save(fig, out / "tuning_features.png", "Feature settings (mean skill over tasks, LR and LightGBM)",
                 "* chosen, ≈ within one bootstrap SE of the best. " + NOTE.split(". Filled")[0] + ".")


def by_task(t: pd.DataFrame, out: Path, name: str, title: str, draw, width: float = 3.6) -> Path:
    tasks = list(dict.fromkeys(t["task"]))
    fig, axes = _figure(1, len(tasks), (width * len(tasks), 3.0), sharey=False)
    for ax, task in zip(axes[0], tasks):
        _style(ax, task)
        draw(ax, t[t["task"] == task].reset_index(drop=True))
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    return _save(fig, out / name, title, NOTE)


def draw_lr(ax, d):
    d = d.sort_values("C")
    ax.plot(d["C"], d["skill"], color=LR, lw=2, zorder=3)
    _points(ax, d["C"].to_numpy(), d, LR)
    ax.set_xscale("log")
    ax.set_xlabel("C (smaller = stronger regularisation)", fontsize=8, color=INK2)
    ax.set_ylabel("skill", fontsize=8, color=INK2)


def draw_lightgbm(ax, d):
    rounds = d[d["round"].astype(str) != "final_rate"].copy()
    rounds["r"] = rounds["round"].astype(int)
    key = ["num_leaves", "min_child_samples", "colsample_bytree", "subsample", "reg_lambda"]
    for _, g in rounds.groupby(key):  # a line per candidate that went on
        if len(g) > 1:
            g = g.sort_values("r")
            ax.plot(g["r"], g["skill"], color=GBM, lw=1, alpha=0.5, zorder=2)
    last = rounds["r"].max()
    early = rounds[rounds["r"] < last]
    ax.scatter(early["r"], early["skill"], s=18, color=MUTED, alpha=0.6, linewidth=0, zorder=3)
    _points(ax, rounds.loc[rounds["r"] == last, "r"].to_numpy(),
            rounds[rounds["r"] == last].reset_index(drop=True), GBM)
    fin = d[d["round"].astype(str) == "final_rate"]
    if len(fin):
        x = np.full(len(fin), last + 0.6)
        ax.scatter(x, fin["skill"], s=40, marker="D", color=GBM, edgecolor=SURFACE, zorder=4)
        if fin["chosen"].eq(True).any():
            ax.scatter(x, fin["skill"], s=150, facecolor="none", edgecolor=INK, linewidth=1.5, zorder=5)
    rows = rounds.groupby("r")["rows"].first()
    ticks = list(rows.index) + ([last + 0.6] if len(fin) else [])
    labels = [f"{r}\n{n / 1000:.0f}k rows" for r, n in rows.items()] + (
        [f"lower rate\n{fin['learning_rate'].iloc[0]}"] if len(fin) else [])
    ax.set_xticks(ticks, labels)
    ax.set_xlabel("round (grey: dropped)", fontsize=8, color=INK2)
    ax.set_ylabel("skill", fontsize=8, color=INK2)


def ebm(t: pd.DataFrame, out: Path) -> Path:
    tasks = list(dict.fromkeys(t["task"]))
    fig, axes = _figure(1, len(tasks), (3.8 * len(tasks), 0.45 * t.groupby("task").size().max() + 1.6))
    for ax, task in zip(axes[0], tasks):
        _style(ax, task, grid_axis="x")
        d = t[t["task"] == task].reset_index(drop=True)
        keys = [c for c in ("interactions", "max_bins", "learning_rate") if c in d]
        y = np.arange(len(d))
        inside = d["within_noise"].eq(True).to_numpy()
        x = d["skill"].to_numpy()
        ax.scatter(x[inside], y[inside], s=40, color=EBM, edgecolor=SURFACE, linewidth=1.5, zorder=4)
        ax.scatter(x[~inside], y[~inside], s=34, facecolor=SURFACE, edgecolor=EBM, linewidth=1.5, zorder=4)
        ch = d["chosen"].eq(True).to_numpy()
        ax.scatter(x[ch], y[ch], s=150, facecolor="none", edgecolor=INK, linewidth=1.5, zorder=5)
        ax.set_yticks(y, [", ".join(f"{k} {r[k]:g}" for k in keys) for _, r in d.iterrows()])
        ax.set_xlabel("skill", fontsize=8, color=INK2)
        ax.margins(x=0.15, y=0.3)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    return _save(fig, out / "tuning_ebm.png", "EBM settings", NOTE)


def learning_curves(c: pd.DataFrame, out: Path) -> list:
    paths = []
    others: dict = {}

    def colour(m):
        return COLORS.get(m) or others.setdefault(m, OTHER_COLORS[min(len(others), len(OTHER_COLORS) - 1)])

    for kind, xlabel, name, title in (
            ("trees", "trees", "learning_curves_lightgbm.png", "LightGBM: tuning log loss as trees are added"),
            ("C", "C (smaller = stronger regularisation)", "learning_curves_lr.png",
             "Logistic regression: tuning log loss per C")):
        d = c[c["x_kind"] == kind]
        if d.empty:
            continue
        tasks = list(dict.fromkeys(d["task"]))
        fig, axes = _figure(1, len(tasks), (3.8 * len(tasks), 3.0))
        for ax, task in zip(axes[0], tasks):
            _style(ax, task)
            for m, g in d[d["task"] == task].groupby("model", sort=False):
                g = g.sort_values("x")
                ax.plot(g["x"], g["tuning_log_loss"], color=colour(m), lw=2,
                        marker="o" if kind == "C" else None, ms=4, label=LABELS.get(m, m))
                best = g.loc[g["tuning_log_loss"].idxmin()]
                ax.scatter([best["x"]], [best["tuning_log_loss"]], s=60, facecolor="none",
                           edgecolor=INK, linewidth=1.2, zorder=5)
            if kind == "C":
                ax.set_xscale("log")
            ax.set_xlabel(xlabel, fontsize=8, color=INK2)
            ax.set_ylabel("tuning log loss", fontsize=8, color=INK2)
        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.tight_layout(rect=(0, 0, 1, 0.8))
        fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.01, 0.9),
                   ncol=min(3, len(labels)), frameon=False, fontsize=8, labelcolor=INK)
        paths.append(_save(fig, out / name, title, "Ring: lowest tuning log loss (the trees kept by "
                           "early stopping)." if kind == "trees" else "Ring: lowest tuning log loss "
                           "(the C kept)."))
    return paths


def main(argv=None) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--tuning", type=Path, required=True, help="output folder of src.models.tune")
    p.add_argument("--results", type=Path, default=None, help="a training run, for learning curves")
    p.add_argument("--out", type=Path, default=None, help="default: <tuning>/figures")
    a = p.parse_args(argv)
    out = a.out or a.tuning / "figures"
    made = [features(pd.read_csv(a.tuning / "features.csv"), out),
            by_task(pd.read_csv(a.tuning / "lr.csv"), out, "tuning_lr.png", "Logistic regression: C", draw_lr),
            by_task(pd.read_csv(a.tuning / "lightgbm.csv"), out, "tuning_lightgbm.png",
                    "LightGBM: successive halving", draw_lightgbm, width=4.2),
            ebm(pd.read_csv(a.tuning / "ebm.csv"), out)]
    if a.results is not None and (a.results / "learning_curves.csv").exists():
        made += learning_curves(pd.read_csv(a.results / "learning_curves.csv"), out)
    for m in made:
        print("->", m)


if __name__ == "__main__":
    main()
