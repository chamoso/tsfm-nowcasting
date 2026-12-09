from __future__ import annotations
from pathlib import Path
import pandas as pd
from src.experiments import figure_style as fs

WINDOW_LABEL = {
    "w12": "3 yr",
    "w20": "5 yr",
    "w40": "10 yr",
    "w60": "15 yr",
    "expanding": "since\n1990",
}
STRATEGY_LABEL = {
    "completed": "TSFM completing the bridge",
    "univariate": "TSFM alone (univariate)",
}
COMPARATOR_TITLE = {
    "bridge": "relative to the bridge",
    "dfm": "relative to the DFM",
    "mean": "relative to the historical mean",
}
STRATEGY_MODELS = {
    "completed": [
        "chronos:masked_blocks",
        "chronos2:masked_blocks",
        "lagllama:masked_blocks",
        "timesfm:masked_blocks",
    ],
    "univariate": [
        "chronos:aggregate_q",
        "chronos2:aggregate_q",
        "lagllama:aggregate_q",
        "timesfm:aggregate_q",
    ],
}
REGIMES = ["w12", "w20", "w40", "w60", "expanding"]


def dose_data(country_rmse: Path) -> pd.DataFrame:
    rmse = pd.read_csv(country_rmse)
    calm = rmse[rmse["episode"] == "normal"]
    wide = calm.pivot_table(index=["country", "regime"], columns="model", values="rmse")
    rows = []
    for comparator in COMPARATOR_TITLE:
        for strategy, models in STRATEGY_MODELS.items():
            ratio = wide[models].div(wide[comparator], axis=0).median(axis=1)
            for (country, regime), value in ratio.items():
                rows.append(
                    {
                        "comparator": comparator,
                        "strategy": strategy,
                        "country": country,
                        "regime": regime,
                        "rank": REGIMES.index(regime) + 1,
                        "ratio": float(value),
                    }
                )
    return pd.DataFrame(rows)


def figure_dose_response(source: Path, figures_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fs.apply_style()
    data = dose_data(source)
    data.to_csv(source.parent / "F6_data_dose_response.csv", index=False)
    comparators = [c for c in COMPARATOR_TITLE if c in set(data["comparator"])]
    fig, axes = plt.subplots(
        1, len(comparators), figsize=(6.6, 2.75), sharey=True, squeeze=False
    )
    for ax, comparator in zip(axes[0], comparators):
        cell = data[data["comparator"] == comparator]
        for i, strategy in enumerate(STRATEGY_LABEL):
            block = cell[cell["strategy"] == strategy]
            if block.empty:
                continue
            stats = block.groupby("rank")["ratio"].quantile([0.25, 0.5, 0.75]).unstack()
            style = fs.series_style(i)
            ax.fill_between(
                stats.index,
                stats[0.25],
                stats[0.75],
                color=style["color"],
                alpha=0.14,
                linewidth=0,
            )
            ax.plot(
                stats.index,
                stats[0.5],
                label=STRATEGY_LABEL[strategy],
                color=style["color"],
                linestyle=style["linestyle"],
                marker=style["marker"],
                markersize=4.5,
                markeredgecolor=fs.SURFACE,
                markeredgewidth=0.8,
                linewidth=1.6,
            )
        ax.axhline(1.0, color=fs.CONTEXT, linewidth=0.8)
        ranks = sorted(cell["rank"].unique())
        regimes = cell.drop_duplicates("rank").set_index("rank")["regime"]
        ax.set_xticks(ranks)
        ax.set_xticklabels(
            [WINDOW_LABEL.get(regimes[r], regimes[r]) for r in ranks], fontsize=7
        )
        ax.set_xlim(min(ranks) - 0.35, max(ranks) + 0.35)
        ax.set_yscale("log")
        ax.set_title(COMPARATOR_TITLE[comparator], loc="left")
        ax.set_xlabel("Estimation window")
        fs.style_axes(ax)
    ticks = [0.7, 0.8, 0.9, 1.0, 1.1, 1.2]
    shown = ticks
    for ax in axes[0]:
        ax.set_ylim(0.66, 1.3)
        ax.set_yticks(shown)
        ax.set_yticklabels([f"{t:g}" for t in shown])
        ax.minorticks_off()
    axes[0][0].set_ylabel("TSFM RMSE ratio (below 1: TSFM better)")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, 1.06),
        fontsize=7.5,
    )
    fig.tight_layout(w_pad=1.2)
    fs.save_figure(fig, figures_dir, "F6_dose_response")
    plt.close(fig)


if __name__ == "__main__":
    figure_dose_response(
        Path("results_oecd/phase2/country_rmse.csv"), Path("results/figures")
    )
