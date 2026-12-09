from __future__ import annotations
from pathlib import Path
from src.experiments import figure_style as fs

BLUE = fs.SERIES_COLORS[0]
ORANGE = fs.SERIES_COLORS[1]
GREY = fs.INK_MUTED


def _tint(hex_color: str, amount: float) -> tuple[float, float, float]:
    rgb = [int(hex_color[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    return tuple((1 - amount * (1 - c) for c in rgb))


def _box(ax, x, y, w, h, *, edge, fill, title=None, body=None, dashed=False):
    from matplotlib.patches import FancyBboxPatch

    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0,rounding_size=0.45",
            linewidth=0.8,
            edgecolor=edge,
            facecolor=fill,
            linestyle=(0, (3, 2)) if dashed else "-",
        )
    )
    cx = x + w / 2
    if title and body:
        ax.text(
            cx,
            y + h - 0.85,
            title,
            ha="center",
            va="top",
            fontsize=7.4,
            fontweight="bold",
            color=fs.INK_PRIMARY,
        )
        ax.text(
            cx,
            y + h - 2.25,
            body,
            ha="center",
            va="top",
            fontsize=6.6,
            color=fs.INK_SECONDARY,
            linespacing=1.25,
        )
    else:
        ax.text(
            cx,
            y + h / 2,
            title or body,
            ha="center",
            va="center",
            fontsize=6.8,
            color=fs.INK_PRIMARY,
            linespacing=1.25,
        )


def _arrow(ax, x0, y0, x1, y1, color=None):
    ax.annotate(
        "",
        xy=(x1, y1),
        xytext=(x0, y0),
        arrowprops={
            "arrowstyle": "-|>,head_length=0.35,head_width=0.18",
            "color": color or fs.INK_SECONDARY,
            "linewidth": 0.8,
            "shrinkA": 0,
            "shrinkB": 0,
        },
    )


def _panel_title(ax, x, y, text):
    ax.text(
        x,
        y,
        text,
        ha="left",
        va="center",
        fontsize=8,
        fontweight="bold",
        color=fs.INK_PRIMARY,
    )


def _panel_parameters(ax):
    _panel_title(ax, 0, 35.2, "(a) Where a model's parameters come from")
    lanes = [
        (
            26.8,
            "Estimated benchmarks",
            GREY,
            [
                "Country's own\nhistory: 5 years\nor since 1990",
                "Estimate\nparameters",
                "Bridge, MIDAS\nor DFM nowcast",
            ],
        ),
        (
            18.8,
            "Pre-trained foundation model (TSFM)",
            ORANGE,
            [
                "Pre-training\ncorpus of\nother series",
                "Parameters fixed\nat inference",
                "TSFM\nnowcast",
            ],
        ),
    ]
    xs, widths, h = ([0.4, 11.0, 20.6], [8.8, 7.8, 8.0], 4.6)
    for y, label, colour, texts in lanes:
        ax.text(
            0.4,
            y + h + 0.9,
            label,
            ha="left",
            va="center",
            fontsize=7,
            color=fs.INK_SECONDARY,
            style="italic",
        )
        for i, (x, w, text) in enumerate(zip(xs, widths, texts)):
            _box(ax, x, y, w, h, edge=colour, fill=_tint(colour, 0.14), body=text)
            if i < 2:
                _arrow(ax, x + w + 0.15, y + h / 2, xs[i + 1] - 0.15, y + h / 2)


def _panel_ragged_edge(ax):
    _panel_title(ax, 31.0, 35.2, "(b) The TSFM completes the ragged edge")
    rows = [
        "Payrolls",
        "Industrial prod.",
        "Retail sales",
        "Housing starts",
        "Sentiment",
    ]
    published_now = [1, 0, 1, 0, 2]
    x0, y_top, cw, ch, gap = (38.2, 30.4, 2.0, 1.75, 0.18)
    ax.text(
        x0 + 1.5 * cw,
        y_top + 1.05,
        "previous\nquarter",
        ha="center",
        va="bottom",
        fontsize=6.4,
        color=fs.INK_SECONDARY,
        linespacing=1.1,
    )
    ax.text(
        x0 + 4.5 * cw,
        y_top + 1.05,
        "current\nquarter",
        ha="center",
        va="bottom",
        fontsize=6.4,
        color=fs.INK_SECONDARY,
        linespacing=1.1,
    )
    from matplotlib.patches import Rectangle

    for r, (name, k) in enumerate(zip(rows, published_now)):
        y = y_top - (r + 1) * ch
        ax.text(
            x0 - 0.4,
            y + ch / 2,
            name,
            ha="right",
            va="center",
            fontsize=6.5,
            color=fs.INK_SECONDARY,
        )
        for c in range(6):
            published = c < 3 + k
            ax.add_patch(
                Rectangle(
                    (x0 + c * cw + gap / 2, y + gap / 2),
                    cw - gap,
                    ch - gap,
                    facecolor=BLUE if published else _tint(ORANGE, 0.35),
                    edgecolor="none" if published else ORANGE,
                    linewidth=0.7,
                    linestyle=(0, (2, 1.5)),
                )
            )
    xq = x0 + 3 * cw
    ax.plot([xq, xq], [y_top - 5 * ch - 0.2, y_top + 0.25], color=fs.AXIS, lw=0.7)
    for i, (fc, ec, text) in enumerate(
        [
            (BLUE, "none", "published by date $t$"),
            (_tint(ORANGE, 0.35), ORANGE, "forecast by the TSFM"),
        ]
    ):
        lx, ly = (x0, y_top - 5 * ch - 1.3 - i * 1.4)
        ax.add_patch(
            Rectangle(
                (lx, ly - 0.5),
                1.1,
                1.0,
                facecolor=fc,
                edgecolor=ec,
                linewidth=0.7,
                linestyle=(0, (2, 1.5)),
            )
        )
        ax.text(
            lx + 1.5,
            ly,
            text,
            ha="left",
            va="center",
            fontsize=6.5,
            color=fs.INK_SECONDARY,
        )
    gx = x0 + 6 * cw
    bx, bw, bh, by = (51.8, 9.0, 6.4, 22.4)
    _arrow(ax, gx + 0.25, by + bh / 2, bx - 0.15, by + bh / 2)
    _box(
        ax,
        bx,
        by,
        bw,
        bh,
        edge=GREY,
        fill=_tint(GREY, 0.14),
        title="Bridge equations",
        body="quarterly mean of\neach indicator\nto GDP growth",
    )
    ox, ow = (61.9, 4.2)
    _arrow(ax, bx + bw + 0.15, by + bh / 2, ox - 0.15, by + bh / 2)
    _box(
        ax,
        ox,
        by + 1.0,
        ow,
        bh - 2.0,
        edge=fs.INK_SECONDARY,
        fill="white",
        body="GDP\nnowcast",
    )
    ax.text(
        bx + bw / 2,
        by - 0.9,
        "partial-quarter bridge:\npublished months only",
        ha="center",
        va="top",
        fontsize=6.2,
        color=fs.INK_MUTED,
        linespacing=1.15,
    )


def _panel_design(ax):
    _panel_title(
        ax, 0, 13.6, "(c) Testing the pattern out of sample, then stress-testing it"
    )
    stages = [
        (
            "Generate",
            "United States,\nALFRED vintages,\n1,040 weekly\nnowcasts",
            BLUE,
            False,
        ),
        ("Observe", "TSFMs lead\nwhere the\nestimation history\nis short", GREY, False),
        (
            "Phase 1",
            "19 OECD\neconomies, families\nO1 to O3 fixed\nbefore any run",
            ORANGE,
            True,
        ),
        (
            "Phase 2",
            "stronger benchmarks,\nAR completion,\nfive windows;\ntimestamped",
            ORANGE,
            True,
        ),
        (
            "Verdict",
            "scored against the\nbridge, the DFM\nand the historical\nmean",
            GREY,
            False,
        ),
    ]
    w, h, y, step = (11.9, 8.6, 2.6, 13.35)
    for i, (title, body, colour, dashed) in enumerate(stages):
        x = 0.4 + i * step
        _box(
            ax,
            x,
            y,
            w,
            h,
            edge=colour,
            fill=_tint(colour, 0.12),
            title=title,
            body=body,
            dashed=dashed,
        )
        if i < len(stages) - 1:
            _arrow(ax, x + w + 0.2, y + h / 2, x + step - 0.2, y + h / 2)
    notes = [
        (1, "one country: the\npattern is a hypothesis"),
        (2, "new data, never used\nto form the hypothesis"),
        (3, "dashed: registered\nbefore the runs"),
    ]
    for i, text in notes:
        ax.text(
            0.4 + i * step,
            y - 1.0,
            text,
            ha="left",
            va="top",
            fontsize=6.2,
            color=fs.INK_MUTED,
            linespacing=1.15,
        )


def figure_f1_overview(figures_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fs.apply_style()
    fig = plt.figure(figsize=(6.6, 3.55))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(-0.3, 66.3)
    ax.set_ylim(-0.6, 35.9)
    ax.set_axis_off()
    _panel_parameters(ax)
    _panel_ragged_edge(ax)
    _panel_design(ax)
    ax.plot([0, 66], [15.6, 15.6], color=fs.GRID, lw=0.6)
    ax.plot([30.0, 30.0], [16.8, 35.6], color=fs.GRID, lw=0.6)
    fs.save_figure(fig, figures_dir, "F1_overview")
    plt.close(fig)


if __name__ == "__main__":
    figure_f1_overview(Path("results/figures"))
