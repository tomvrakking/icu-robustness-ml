"""One look for every figure: inks, surfaces, colours and the shared figure helpers.

Model names and colours come from `display:` in configs/models.yaml; a model without a colour
there gets a spare one, the same in every figure of the run (never a colour by rank).
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from src.models.registry import display  # noqa: E402

INK, INK2, MUTED = "#0b0b0b", "#52514e", "#8a8984"          # titles, labels, quiet marks
GRID, AXIS, SURFACE = "#e1e0d9", "#c3c2b7", "#fcfcfb"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#6250d6"]  # series of one figure, not models
DIVERGING = ["#2a78d6", "#f0efec", "#e34948"]                 # low, middle, high
SPARE_MODEL_COLOURS = ["#6a4ce2", "#8a8a8a", "#191919"]
_spares: dict = {}


def model_label(m: str, short: bool = True) -> str:
    return display(m, short=short)[0]


def model_colour(m: str) -> str:
    own = display(m)[1]
    if own:
        return own
    return _spares.setdefault(m, SPARE_MODEL_COLOURS[min(len(_spares), len(SPARE_MODEL_COLOURS) - 1)])


def model_legend(models, extra=(), short: bool = True) -> list:
    h = [Line2D([], [], color=model_colour(m), marker="o", linestyle="-", linewidth=2,
                markersize=6, label=model_label(m, short)) for m in models]
    return h + list(extra)


def style_axes(ax, title=None, grid_axis="y"):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=8, length=0)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    if title:
        ax.set_title(title, loc="left", fontsize=10, color=INK, fontweight="bold", pad=6)


def new_figure(nrows, ncols, size, **kw):
    fig, axes = plt.subplots(nrows, ncols, figsize=size, squeeze=False, **kw)
    fig.patch.set_facecolor(SURFACE)
    return fig, axes


def save_figure(fig, path: Path, title: str, note: str = None, dpi: int = 160) -> Path:
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, color=INK, fontweight="bold")
    if note:
        fig.text(0.01, -0.01, note, ha="left", va="top", fontsize=7.5, color=INK2, wrap=True)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    return path
