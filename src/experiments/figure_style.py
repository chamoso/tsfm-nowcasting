from __future__ import annotations
import itertools
from pathlib import Path
import numpy as np

SURFACE = "#fcfcfb"
INK_PRIMARY = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
SERIES_COLORS = ["#2a78d6", "#eb6834", "#1baf7a"]
SERIES_DASHES = ["-", "--", ":"]
SERIES_MARKERS = ["o", "s", "^"]
CONTEXT = INK_MUTED
STATE_PUBLISHED = "#2a78d6"
STATE_MISSING = "#eceae4"
MAX_SERIES_PER_PANEL = len(SERIES_COLORS)


def apply_style() -> None:
    import matplotlib as mpl

    mpl.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "font.family": "sans-serif",
            "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
            "font.size": 8.5,
            "axes.titlesize": 9.5,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 7.5,
            "axes.edgecolor": AXIS,
            "axes.labelcolor": INK_SECONDARY,
            "axes.titlecolor": INK_PRIMARY,
            "xtick.color": INK_MUTED,
            "ytick.color": INK_MUTED,
            "xtick.labelcolor": INK_SECONDARY,
            "ytick.labelcolor": INK_SECONDARY,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "grid.linestyle": "-",
            "axes.grid": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "lines.linewidth": 1.6,
            "lines.solid_capstyle": "round",
            "legend.frameon": False,
            "figure.dpi": 150,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def style_axes(ax, *, xgrid: bool = False, ygrid: bool = True) -> None:
    ax.set_axisbelow(True)
    for axis, visible in (("y", ygrid), ("x", xgrid)):
        if visible:
            ax.grid(True, axis=axis, color=GRID, linewidth=0.6, linestyle="-")
        else:
            ax.grid(False, axis=axis)
    ax.tick_params(length=2.5, width=0.6, color=AXIS)
    for side in ("left", "bottom"):
        ax.spines[side].set_linewidth(0.6)


def series_style(index: int) -> dict:
    return {
        "color": SERIES_COLORS[index % len(SERIES_COLORS)],
        "linestyle": SERIES_DASHES[index % len(SERIES_DASHES)],
        "marker": SERIES_MARKERS[index % len(SERIES_MARKERS)],
    }


def label_line_end(ax, x, y, text: str, color: str, *, dx: float = 0.0) -> None:
    ax.annotate(
        text,
        xy=(x, y),
        xytext=(4 + dx, 0),
        textcoords="offset points",
        va="center",
        ha="left",
        fontsize=7.5,
        color=INK_SECONDARY,
    )


def spread_labels(values, min_gap: float) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    out = values.copy()
    order = np.argsort(values, kind="stable")
    for previous, current in itertools.pairwise(order):
        if out[current] - out[previous] < min_gap:
            out[current] = out[previous] + min_gap
    return out


def save_figure(fig, figures_dir: Path, name: str) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "png"):
        fig.savefig(
            figures_dir / f"{name}.{extension}",
            bbox_inches="tight",
            dpi=300 if extension == "png" else None,
            facecolor=SURFACE,
        )
