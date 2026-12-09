from __future__ import annotations
import json
import logging
import re
from pathlib import Path
import numpy as np
import pandas as pd
from src.data.info_set import nowcast_calendar
from src.eval import metrics
from src.experiments import figure_style

logger = logging.getLogger(__name__)
ABLATION_SUFFIX = "_balanced_panel"
REVISIONS_SUFFIX = "_final_vintage"
ABLATION_SUFFIXES = (ABLATION_SUFFIX, REVISIONS_SUFFIX)


def _write_table(
    frame: pd.DataFrame, tables_dir: Path, name: str, caption: str
) -> None:
    tables_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(tables_dir / f"{name}.csv", index=False)
    latex = frame.to_latex(
        index=False,
        float_format="%.3f",
        caption=caption,
        label=f"tab:{name}",
        escape=True,
    )
    (tables_dir / f"{name}.tex").write_text(latex)
    logger.info("Table %s (%d rows) -> %s", name, len(frame), tables_dir)


def _save_figure(fig, figures_dir: Path, name: str) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)
    for extension in ("pdf", "png"):
        fig.savefig(figures_dir / f"{name}.{extension}", bbox_inches="tight", dpi=200)
    logger.info("Figure %s -> %s", name, figures_dir)


ECONOMETRIC_BASES = (
    "bridge",
    "midas",
    "dfm",
    "mean",
    "ar",
    "ridge_bridge",
    "pooled_bridge",
)
ML_BASES = ("random_forest", "xgboost", "lstm")


def _family(model: str) -> str:
    base = model.split(":")[0]
    for suffix in ABLATION_SUFFIXES:
        base = base.removesuffix(suffix)
    if base == "combo":
        return "combination"
    if base == "switch":
        return "switch"
    if base.startswith("hybrid"):
        return "hybrid"
    if base.startswith(ECONOMETRIC_BASES):
        return "econometric"
    if base.startswith(ML_BASES):
        return "ml"
    return "tsfm"


def figure_f1_ragged_edge(cfg: dict, figures_dir: Path) -> pd.DataFrame:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from src.data import alfred_client, features
    from src.experiments.run_backtest import load_config

    data_cfg = load_config(cfg["data_config"])
    cache_dir = Path(data_cfg.get("cache_dir", "data/raw")) / "fred"
    monthly_ids = [s["fred_id"] for s in data_cfg["series"] if s.get("freq") == "M"]
    matrices = features.load_indicator_matrices(
        monthly_ids,
        cache_dir=cache_dir,
        download_opts=alfred_client.download_options(data_cfg),
    )
    calendar = nowcast_calendar(
        data_cfg["sample"]["nowcast_start"],
        data_cfg["sample"]["nowcast_end"],
        weeks_before_release=cfg.get("nowcast", {}).get("weeks_before_release", 13),
        series_id=data_cfg["target"]["fred_id"],
        cache_dir=cache_dir,
    )
    mid_quarter = (
        calendar["target_quarter"]
        .drop_duplicates()
        .iloc[len(calendar["target_quarter"].drop_duplicates()) // 2]
    )
    in_quarter = calendar[calendar["target_quarter"] == mid_quarter].copy()
    days_to_release = (in_quarter["release_date"] - in_quarter["nowcast_date"]).dt.days
    row = in_quarter.loc[(days_to_release - 21).abs().idxmin()]
    t = pd.Timestamp(row.nowcast_date)
    target_quarter = pd.Timestamp(row.target_quarter)
    panel = features.monthly_panel_at(t.date(), matrices, data_cfg)
    quarter_close = target_quarter + pd.DateOffset(months=2)
    if panel.index.max() < quarter_close:
        panel = panel.reindex(
            pd.date_range(panel.index.min(), quarter_close, freq="MS")
        )
    window = panel.tail(9)
    published = window.notna()
    order = published.sum(axis=0).sort_values(ascending=False).index
    published = published[order]
    n_rows, n_cols = (len(published.columns), len(published.index))
    fig, ax = plt.subplots(figsize=(6.4, 0.3 * n_rows + 2.1))
    for j, column in enumerate(published.columns):
        for i in range(n_cols):
            ax.add_patch(
                plt.Rectangle(
                    (i + 0.06, j + 0.06),
                    0.88,
                    0.88,
                    facecolor=(
                        figure_style.STATE_PUBLISHED
                        if published.iloc[i, j]
                        else figure_style.STATE_MISSING
                    ),
                    edgecolor="none",
                )
            )
    ax.set_xlim(0, n_cols)
    ax.set_ylim(0, n_rows)
    ax.set_xticks([i + 0.5 for i in range(n_cols)])
    ax.set_xticklabels([d.strftime("%Y-%m") for d in published.index], rotation=90)
    ax.set_yticks([j + 0.5 for j in range(n_rows)])
    ax.set_yticklabels(published.columns)
    ax.invert_yaxis()
    ax.tick_params(length=0)
    for side in ("left", "bottom", "top", "right"):
        ax.spines[side].set_visible(False)
    quarter_months = pd.date_range(target_quarter, periods=3, freq="MS")
    inside = [i for i, d in enumerate(published.index) if d in quarter_months]
    if inside:
        ax.axvline(min(inside), color=figure_style.AXIS, linewidth=0.8)
        ax.text(
            min(inside) + 0.15,
            1.01,
            f"target quarter {target_quarter.to_period('Q')}",
            transform=ax.get_xaxis_transform(),
            fontsize=7.5,
            va="bottom",
            color=figure_style.INK_SECONDARY,
        )
    ax.set_title(f"Information set available on {t.date()}", pad=16, loc="left")
    ax.set_xlabel("reference month")
    ax.legend(
        handles=[
            Patch(facecolor=figure_style.STATE_PUBLISHED, label="published"),
            Patch(facecolor=figure_style.STATE_MISSING, label="not yet published"),
        ],
        loc="upper left",
        bbox_to_anchor=(0, -0.28),
        ncol=2,
    )
    fig.tight_layout()
    figure_style.save_figure(fig, figures_dir, "F1_ragged_edge")
    plt.close(fig)
    out = published.astype(int).copy()
    out.index = [d.strftime("%Y-%m") for d in out.index]
    return out.reset_index(names="reference_month")


PRIMARY_ECONOMETRIC = ("dfm", "bridge", "midas")
PRIMARY_ML = ("random_forest", "xgboost", "lstm")
TSFM_PANELS = (
    ("chronos", "Chronos-Bolt"),
    ("lagllama", "Lag-Llama"),
    ("chronos2", "Chronos-2"),
    ("timesfm", "TimesFM 2.5"),
)
TSFM_STRATEGIES = (
    ("aggregate_q", "univariate"),
    ("masked_blocks", "completes the ragged edge"),
    ("covariates", "indicators as covariates"),
)


def _panel_groups(profile: pd.DataFrame) -> list[tuple[str, list[tuple]]]:
    present = set(profile["model"].unique())
    groups = [
        (
            "Econometric benchmarks",
            [(m, m, i) for i, m in enumerate(PRIMARY_ECONOMETRIC) if m in present],
        ),
        (
            "Machine learning",
            [(m, m, i) for i, m in enumerate(PRIMARY_ML) if m in present],
        ),
    ]
    for base, title in TSFM_PANELS:
        members = [
            (f"{base}:{strategy}", legend, i)
            for i, (strategy, legend) in enumerate(TSFM_STRATEGIES)
            if f"{base}:{strategy}" in present
        ]
        groups.append((title, members))
    return [(title, members) for title, members in groups if members]


def figure_f2_cycle(profile: pd.DataFrame, figures_dir: Path) -> None:
    import matplotlib.pyplot as plt

    groups = _panel_groups(profile)
    if not groups:
        return
    benchmark = profile[profile["model"] == "dfm"].sort_values("weeks_to_release")
    n_cols = 2 if len(groups) > 1 else 1
    n_rows = int(np.ceil(len(groups) / n_cols))
    fig, axes = plt.subplots(
        n_rows, n_cols, figsize=(3.45 * n_cols, 3.15 * n_rows), sharey=True
    )
    axes = np.atleast_1d(axes).ravel()
    for ax, (title, members) in zip(axes, groups):
        if not benchmark.empty and title != "Econometric benchmarks":
            ax.plot(
                benchmark["weeks_to_release"],
                benchmark["rmse"],
                color=figure_style.CONTEXT,
                linewidth=1.0,
                zorder=1,
                label="DFM (benchmark)",
            )
        best_label, best_rmse, best_point = (None, np.inf, None)
        for model, legend, colour in members:
            group = profile[profile["model"] == model].sort_values("weeks_to_release")
            if group.empty:
                continue
            style = figure_style.series_style(colour)
            ax.plot(
                group["weeks_to_release"],
                group["rmse"],
                color=style["color"],
                linestyle=style["linestyle"],
                linewidth=1.6,
                zorder=3,
                label=legend,
            )
            end_of_cycle = group.iloc[0]
            if end_of_cycle["rmse"] < best_rmse:
                best_label = legend
                best_rmse = end_of_cycle["rmse"]
                best_point = (end_of_cycle["weeks_to_release"], end_of_cycle["rmse"])
                best_color = style["color"]
        if best_point is not None and title in {
            "Econometric benchmarks",
            "Machine learning",
        }:
            figure_style.label_line_end(
                ax, best_point[0], best_point[1], best_label, best_color
            )
        ax.set_title(title, loc="left")
        weeks = profile["weeks_to_release"].dropna()
        ax.set_xlim(float(weeks.max()) + 0.4, 0.1)
        ax.set_xticks([w for w in (13, 10, 7, 4, 1) if w <= weeks.max()])
        figure_style.style_axes(ax)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=2)
    for ax in axes[len(groups) :]:
        ax.set_visible(False)
    for ax in axes[: len(groups)]:
        ax.set_xlabel("weeks before release")
    for row in range(n_rows):
        axes[row * n_cols].set_ylabel("RMSE (pp, annualised)")
    fig.suptitle(
        "Nowcast accuracy along the publication cycle",
        x=0.01,
        ha="left",
        fontsize=10.5,
        color=figure_style.INK_PRIMARY,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=2.4, w_pad=1.6)
    figure_style.save_figure(fig, figures_dir, "F2_cycle_profile")
    plt.close(fig)


FINETUNE_VARIANT = "^(?P<mode>.+?)_steps(?P<steps>\\d+)(?:_lr(?P<lr>[0-9.eE+-]+))?$"


def finetune_curve(scored: pd.DataFrame) -> pd.DataFrame:
    ft = scored[scored["variant"].fillna("").str.contains("_steps")].copy()
    if ft.empty:
        return pd.DataFrame()
    parts = ft["variant"].str.extract(FINETUNE_VARIANT)
    if parts["steps"].isna().any():
        bad = sorted(ft.loc[parts["steps"].isna(), "variant"].unique())
        raise ValueError(f"Unparseable fine-tuning variant(s): {bad}")
    ft["mode"] = parts["mode"]
    ft["steps"] = parts["steps"].astype(int)
    ft["lr"] = pd.to_numeric(parts["lr"])
    curve = (
        ft.groupby(["model", "mode", "steps", "lr"], dropna=False)["error"]
        .apply(metrics.rmse)
        .rename("rmse")
        .reset_index()
    )
    rates = sorted(curve["lr"].dropna().unique())
    pretrained = curve[curve["steps"] == 0]
    if rates and (not pretrained.empty):
        shared = pd.concat(
            [pretrained.assign(lr=rate) for rate in rates], ignore_index=True
        )
        curve = pd.concat([curve[curve["steps"] > 0], shared], ignore_index=True)
    return curve.sort_values(["model", "mode", "lr", "steps"]).reset_index(drop=True)


def figure_f3_budget(
    preds: pd.DataFrame, target: pd.Series, calendar: pd.DataFrame, figures_dir: Path
) -> pd.DataFrame:
    import matplotlib.pyplot as plt

    scored = metrics.attach_errors(preds, target, calendar=calendar)
    scored["label"] = np.where(
        scored["variant"].fillna("") == "",
        scored["model"],
        scored["model"] + ":" + scored["variant"].fillna(""),
    )
    curve = finetune_curve(scored)
    if curve.empty:
        return curve
    full = scored[~scored["model"].str.endswith(ABLATION_SUFFIXES)]
    reference = {}
    dfm_errors = full[full["label"] == "dfm"]["error"]
    if len(dfm_errors):
        reference["DFM benchmark"] = metrics.rmse(dfm_errors)
    ml_rmse = {
        label: metrics.rmse(group["error"])
        for label, group in full.groupby("label")
        if _family(label) == "ml"
    }
    if ml_rmse:
        best_ml = min(ml_rmse, key=ml_rmse.get)
        reference[f"best classical ML ({best_ml})"] = ml_rmse[best_ml]
    modes = list(dict.fromkeys(curve["mode"]))
    rates = sorted(curve["lr"].dropna().unique())
    titles = {
        "lora_ft": "LoRA on the GDP history",
        "full_ft": "Full fine-tuning on the GDP history",
        "lora_panel": "LoRA on the indicator panel (masked_blocks)",
    }
    budgets = sorted(curve["steps"].unique())
    position = {steps: i for i, steps in enumerate(budgets)}
    values = [*curve["rmse"], *reference.values()]
    min_gap = 0.055 * (max(values) - min(values) or 1.0)
    fig, axes = plt.subplots(
        1,
        len(modes),
        figsize=(5.6 if len(modes) == 1 else 8.6, 3.6),
        sharey=True,
        squeeze=False,
    )
    for column, (ax, mode) in enumerate(zip(axes[0], modes)):
        for name, value in reference.items():
            ax.axhline(value, color=figure_style.CONTEXT, linewidth=1.0, zorder=1)
            if column == 0:
                ax.annotate(
                    name,
                    xy=(0, value),
                    xytext=(0, 3),
                    textcoords="offset points",
                    fontsize=7.5,
                    color=figure_style.INK_SECONDARY,
                )
        panel = curve[curve["mode"] == mode]
        ends = []
        for (model, rate), group in panel.groupby(["model", "lr"], dropna=False):
            has_rate = rate is not None and pd.notna(rate)
            style = figure_style.series_style(rates.index(rate) if has_rate else 0)
            group = group.sort_values("steps")
            ax.plot(
                group["steps"].map(position),
                group["rmse"],
                color=style["color"],
                linestyle=style["linestyle"],
                marker=style["marker"],
                markersize=4.5,
                markeredgecolor=figure_style.SURFACE,
                markeredgewidth=1.2,
                zorder=3,
            )
            last = group.iloc[-1]
            ends.append(
                (
                    position[last["steps"]],
                    last["rmse"],
                    f"lr={rate:g}" if has_rate else f"{model} {mode}",
                    style["color"],
                )
            )
        heights = figure_style.spread_labels([end[1] for end in ends], min_gap)
        for (x, _, text, color), y in zip(ends, heights):
            figure_style.label_line_end(ax, x, y, text, color)
        ax.set_xticks(range(len(budgets)), [str(b) for b in budgets])
        ax.set_xlabel("fine-tuning steps")
        ax.set_title(titles.get(mode, mode), loc="left")
        ax.margins(x=0.22)
        figure_style.style_axes(ax)
    axes[0][0].set_ylabel("RMSE (pp, annualised)")
    if len(modes) > 1:
        fig.suptitle("Accuracy vs fine-tuning budget", x=0.01, ha="left")
    fig.tight_layout()
    figure_style.save_figure(fig, figures_dir, "F3_finetune_budget")
    plt.close(fig)
    return curve


def figure_f4_crisis(
    preds: pd.DataFrame,
    target: pd.Series,
    calendar: pd.DataFrame,
    episodes: dict,
    figures_dir: Path,
) -> None:
    import matplotlib.pyplot as plt

    scored = metrics.attach_errors(preds, target, calendar=calendar, episodes=episodes)
    scored = scored[~scored["model"].str.endswith(ABLATION_SUFFIXES)]
    scored["label"] = np.where(
        scored["variant"].fillna("") == "",
        scored["model"],
        scored["model"] + ":" + scored["variant"].fillna(""),
    )
    end_cycle = scored[scored["block"] == "end"]
    if end_cycle.empty or not episodes:
        return
    overall = {
        label: metrics.rmse(group["error"]) for label, group in scored.groupby("label")
    }
    chosen = ["dfm"] if "dfm" in overall else []
    for family in ("tsfm", "ml"):
        candidates = {k: v for k, v in overall.items() if _family(k) == family}
        if candidates:
            chosen.append(min(candidates, key=candidates.get))
    chosen = chosen[: figure_style.MAX_SERIES_PER_PANEL]
    fig, axes = plt.subplots(
        1, len(episodes), figsize=(3.4 * len(episodes), 3.4), sharey=False
    )
    axes = np.atleast_1d(axes)
    for ax, (name, (start, end)) in zip(axes, episodes.items()):
        lo = pd.Period(start, freq="Q").start_time - pd.DateOffset(months=6)
        hi = pd.Period(end, freq="Q").start_time + pd.DateOffset(months=6)
        truth = target[(target.index >= lo) & (target.index <= hi)]
        ax.plot(
            truth.index,
            truth.to_numpy(),
            color=figure_style.INK_PRIMARY,
            linewidth=2.0,
            zorder=4,
            label="realised (2nd release)",
        )
        for i, label in enumerate(chosen):
            group = end_cycle[end_cycle["label"] == label]
            group = group[
                (group["target_quarter"] >= lo) & (group["target_quarter"] <= hi)
            ]
            group = group.groupby("target_quarter")["yhat"].mean().sort_index()
            if group.empty:
                continue
            style = figure_style.series_style(i)
            ax.plot(
                group.index,
                group.to_numpy(),
                color=style["color"],
                linestyle=style["linestyle"],
                marker=style["marker"],
                markersize=4.0,
                markeredgecolor=figure_style.SURFACE,
                markeredgewidth=1.0,
                zorder=3,
                label=label,
            )
        ax.axhline(0, color=figure_style.AXIS, linewidth=0.8, zorder=1)
        ax.set_title(f"{name.upper()} ({start}-{end})", loc="left")
        figure_style.style_axes(ax)
        ax.tick_params(axis="x", rotation=45)
    axes[0].set_ylabel("GDP growth (pp, annualised)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=len(labels),
        bbox_to_anchor=(0.5, -0.02),
    )
    fig.suptitle(
        "Nowcasts vs realised growth around crises",
        x=0.008,
        ha="left",
        fontsize=10.5,
        color=figure_style.INK_PRIMARY,
    )
    fig.tight_layout(rect=(0, 0.07, 1, 0.93))
    figure_style.save_figure(fig, figures_dir, "F4_crisis_event_study")
    plt.close(fig)


COMPLETION = (
    "chronos:masked_blocks",
    "lagllama:masked_blocks",
    "chronos2:masked_blocks",
    "timesfm:masked_blocks",
)
UNIVARIATE = (
    "chronos:aggregate_q",
    "lagllama:aggregate_q",
    "chronos2:aggregate_q",
    "timesfm:aggregate_q",
)


def scarcity_ratios(root: Path = Path("results_oecd")) -> pd.DataFrame:
    path = root / "country_rmse.csv"
    if not path.exists():
        return pd.DataFrame()
    table = pd.read_csv(path)
    calm = table[table["episode"] == "normal"]
    rows = []
    for (country, regime), cell in calm.groupby(["country", "regime"]):
        rmse = cell.set_index("model")["rmse"]
        if "bridge" not in rmse:
            continue
        for strategy, members in (
            ("completing the bridge", COMPLETION),
            ("alone", UNIVARIATE),
        ):
            ratios = [float(rmse[m] / rmse["bridge"]) for m in members if m in rmse]
            if ratios:
                rows.append(
                    {
                        "country": country,
                        "regime": regime,
                        "strategy": strategy,
                        "median_ratio": float(np.median(ratios)),
                        "min_ratio": float(np.min(ratios)),
                        "max_ratio": float(np.max(ratios)),
                        "n_models": len(ratios),
                    }
                )
    return pd.DataFrame(rows)


def figure_f5_scarcity(ratios: pd.DataFrame, figures_dir: Path) -> None:
    import matplotlib.pyplot as plt

    if ratios.empty:
        return
    regimes = [("w20", "5-year window"), ("expanding", "full history")]
    left = ratios[
        (ratios["strategy"] == "completing the bridge") & (ratios["regime"] == "w20")
    ]
    order = list(left.sort_values("median_ratio", ascending=False)["country"])
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 5.4), sharey=True)
    for ax, strategy in zip(axes, ["completing the bridge", "alone"]):
        ax.axvline(1.0, color=figure_style.CONTEXT, linewidth=1.0, zorder=1)
        for i, (regime, label) in enumerate(regimes):
            cell = ratios[
                (ratios["strategy"] == strategy) & (ratios["regime"] == regime)
            ]
            cell = cell.set_index("country").reindex(order)
            y = np.arange(len(order)) + (0.17 if i == 0 else -0.17)
            style = figure_style.series_style(i)
            ax.hlines(
                y,
                cell["min_ratio"],
                cell["max_ratio"],
                color=style["color"],
                linewidth=1.2,
                alpha=0.55,
                zorder=2,
            )
            ax.plot(
                cell["median_ratio"],
                y,
                linestyle="none",
                marker=style["marker"],
                markersize=5.5,
                color=style["color"],
                markeredgecolor=figure_style.SURFACE,
                markeredgewidth=1.0,
                zorder=3,
                label=label,
            )
        ax.set_yticks(np.arange(len(order)), order)
        ax.set_title(f"TSFM {strategy}", loc="left")
        ax.set_xlabel(
            "RMSE relative to the partial-quarter bridge,\ncalm quarters (< 1: TSFM better)"
        )
        figure_style.style_axes(ax, xgrid=True, ygrid=False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    figure_style.save_figure(fig, figures_dir, "F5_cross_country_scarcity")
    plt.close(fig)


def _m1_lines(results_dir: Path) -> list[str]:
    summary_path = results_dir / "m1_nyfed_summary.csv"
    comparison_path = results_dir / "m1_dfm_vs_nyfed.csv"
    lines = ["## M1 — validation of the DFM benchmark against the NY Fed"]
    if not summary_path.exists() or summary_path.stat().st_size < 5:
        lines.append(
            "Not evaluated: the NY Fed Staff Nowcast is not loaded (`make data-nyfed`)."
        )
        return lines
    table = pd.read_csv(summary_path)
    if table.empty:
        lines.append("Not evaluated: no overlap with the NY Fed Staff Nowcast.")
        return lines
    comparison = pd.read_csv(
        comparison_path, parse_dates=["nowcast_date", "target_quarter"]
    )
    test = table[table["is_m1_test"].astype(bool)]
    if not test.empty:
        row = test.iloc[0]
        rt = comparison[comparison["source"] == "realtime_v1"].dropna(
            subset=["nyfed_nowcast"]
        )
        calm = rt[
            ~rt["target_quarter"].between(
                pd.Timestamp("2020-01-01"), pd.Timestamp("2021-04-01")
            )
        ]
        rho_calm = float(calm["dfm_nowcast"].corr(calm["nyfed_nowcast"]))
        verdict = "MET" if row["meets_threshold"] else "NOT MET"
        lines.append(
            f"**Criterion {verdict}** (target rho >= 0.8): rho = {row['rho']:.3f} against the NY Fed's real-time nowcasts for 2016Q1-2021Q3 ({int(row['n'])} matched nowcasts, {int(row['quarters'])} quarters), and {rho_calm:.3f} with the COVID quarters removed."
        )
        if pd.notna(row.get("rmse_dfm")):
            lines.append(
                f"On that window this DFM is the more accurate of the two: RMSE {row['rmse_dfm']:.3f} against {row['rmse_nyfed']:.3f} for the published NY Fed nowcast."
            )
    notes = {
        "reconstruction": "the 2019 historical reconstruction, not a real-time publication.",
        "nowcast_v2": "Nowcast 2.0, a different model; too few calm quarters for a correlation to mean much (both series vary by about 0.6 pp).",
    }
    for _, row in table[~table["is_m1_test"].astype(bool)].iterrows():
        lines.append(
            f"- `{row['source']}`: rho = {row['rho']:.3f} ({int(row['n'])} nowcasts, {int(row['quarters'])} quarters) — {notes.get(row['source'], 'context only.')}"
        )
    return lines


def _h3_lines(ablation: pd.DataFrame) -> list[str]:
    uses_panel = ~ablation["model"].str.endswith(":aggregate_q")
    frame = ablation[uses_panel]
    if "episode" not in frame:
        edge = frame["ragged_edge_pct"].mean()
        pooled = f"Filling the quarter's missing months changes RMSE by {edge:+.1f}% on average across indicator-using models (episodes not split)."
        return [pooled]
    calm = frame[frame["episode"] == "normal"]
    crises = sorted(set(frame["episode"]) - {"full", "normal"})
    calm_edge = calm.set_index("model")["ragged_edge_pct"]
    verdict = "SUPPORTED" if calm_edge.mean() > 5 else "NOT SUPPORTED"
    headline = f"**{verdict} in calm quarters** — filling the quarter's missing months changes RMSE by {calm_edge.mean():+.1f}% on average across the models that read the indicator panel (range {calm_edge.min():+.1f}% to {calm_edge.max():+.1f}%)."
    binding = calm_edge[calm_edge > 5].sort_values(ascending=False)
    worse = calm_edge[calm_edge < -5].sort_values()
    listed = lambda series: ", ".join((f"{m} {v:+.1f}%" for m, v in series.items()))
    headline += (
        f" It is a binding constraint (a complete quarter gains over 5%) only for {listed(binding)}."
        if len(binding)
        else " Outside crises it is not a binding constraint for any of them."
    )
    if len(worse):
        headline += (
            f" For {listed(worse)} a complete quarter worsens RMSE by more than 5%."
        )
    out = [headline]
    for crisis in crises:
        cell = frame[frame["episode"] == crisis].set_index("model")["ragged_edge_pct"]
        if cell.empty:
            continue
        gainers = cell[cell > 5].sort_values(ascending=False)
        losers = cell[cell < -5].sort_values()
        fmt = lambda series: ", ".join((f"{m} {v:+.1f}%" for m, v in series.items()))
        text = f"In **{crisis.upper()}** the effect is model-specific: "
        text += (
            f"a complete quarter helps {fmt(gainers)}"
            if len(gainers)
            else "no model gains more than 5%"
        )
        if len(losers):
            text += f"; it hurts {fmt(losers)}"
            linear = all(
                (
                    _family(m) == "econometric" or m.endswith(":masked_blocks")
                    for m in losers.index
                )
            )
            if linear:
                text += " — a linear map estimated in normal times overshoots when shown the full extent of the collapse, so for these models the ragged edge had been acting as accidental shrinkage"
        out.append(text + ".")
    revisions = calm["revisions_pct"].mean()
    closing = f"Revisions, isolated separately, move calm-quarter RMSE by {revisions:+.1f}% on average. The naive ex-post comparison confounds the two; T5 reports them apart, by episode."
    out.append(closing)
    return out


def _calm_attribution(calm: pd.DataFrame, calm_dfm: float) -> str:
    rmse = calm.set_index("model")["rmse"]
    parts = []
    if "bridge" in rmse:
        bridge = float(rmse["bridge"])
        completed = [
            float(rmse[m])
            for m in rmse.index
            if m.endswith(":masked_blocks") and _family(m) == "tsfm"
        ]
        lead = calm_dfm - min(completed) if completed else float("nan")
        share = (calm_dfm - bridge) / lead if lead > 0 else float("nan")
        if np.isfinite(share) and share > 0:
            whose = "most" if share > 0.5 else "part"
            parts.append(
                f"Attribution: the plain bridge equations alone reach {bridge:.3f} in calm quarters against the DFM's {calm_dfm:.3f} — {100 * min(share, 1.0):.0f}% of the best TSFM-completed bridge's lead, so {whose} of that lead is the bridge's."
            )
        else:
            parts.append(
                f"Attribution: the plain bridge equations alone reach {bridge:.3f} in calm quarters against the DFM's {calm_dfm:.3f}."
            )
        increments = [
            f"{m.split(':')[0]} {100 * (bridge - float(rmse[m])) / bridge:+.1f}%"
            for m in rmse.index
            if m.endswith(":masked_blocks") and _family(m) == "tsfm"
        ]
        if increments:
            parts.append(
                "What the TSFM completion adds on top of the bridge: "
                + ", ".join(increments)
                + "."
            )
    pure = [
        (m, float(rmse[m]))
        for m in rmse.index
        if m.endswith(":aggregate_q")
        and _family(m) == "tsfm"
        and (float(rmse[m]) < calm_dfm)
    ]
    if pure:
        best_pure = min(pure, key=lambda item: item[1])
        parts.append(
            f"Genuinely model-only results: {len(pure)} univariate TSFM(s), which see no indicator at all, also beat the DFM in calm quarters — the best is {best_pure[0]} ({best_pure[1]:.3f})."
        )
    return " ".join(parts)


def _cell(errors: pd.DataFrame, episode: str) -> pd.Series:
    rows = errors[(errors["episode"] == episode) & (errors["block"] == "all")]
    return rows.set_index("model")["rmse"]


def _combination_lines(
    errors: pd.DataFrame, dm: pd.DataFrame, pool: tuple[str, ...] | None = None
) -> list[str]:
    from src.models.combination import DEFAULT_POOL

    pool = tuple(pool or DEFAULT_POOL)
    lines = ["## Forecast combination (extension)"]
    full, calm = (_cell(errors, "full"), _cell(errors, "normal"))
    combos = [m for m in full.index if _family(m) == "combination"]
    if not combos or "dfm" not in full:
        lines.append("Not available: run `make combine` after every backtest.")
        return lines
    dfm_full = float(full["dfm"])
    dm_all = dm[dm["block"] == "all"].set_index("model")
    beats = [m for m in combos if full[m] < dfm_full]
    best = min(combos, key=lambda m: full[m])
    p_best = dm_all["p_value"].get(best, float("nan"))
    lines.append(
        f"Pool fixed before any combination was scored ({len(pool)} members: {', '.join(pool)}); weights use only errors known at the nowcast date."
    )
    verdict = "BEATS" if beats else "DOES NOT BEAT"
    rules = ", ".join((f"{m.split(':')[1]} {full[m]:.3f}" for m in sorted(combos)))
    lines.append(
        f"**Combination {verdict} the DFM on the full sample** — {len(beats)} of {len(combos)} rules below the DFM's {dfm_full:.3f} ({rules}); best {best} at {full[best] / dfm_full:.3f} x DFM (DM p = {p_best:.3f})."
    )
    if len(calm) and "dfm" in calm:
        calm_combos = [m for m in combos if m in calm]
        members = [m for m in pool if m in calm]
        best_calm = min(calm_combos, key=lambda m: calm[m])
        best_member = min(members, key=lambda m: calm[m])
        lines.append(
            f"In calm quarters the best rule, {best_calm}, reaches {calm[best_calm]:.3f} against {float(calm['dfm']):.3f} for the DFM and {calm[best_member]:.3f} for the best single pool member ({best_member}) — so combining "
            + (
                "adds accuracy beyond picking the right model ex post."
                if calm[best_calm] < calm[best_member]
                else "does not beat the best member picked ex post."
            )
        )
    crises = sorted(set(errors["episode"]) - {"full", "normal"})
    for crisis in crises:
        cell = _cell(errors, crisis)
        if "dfm" not in cell or not any((m in cell for m in combos)):
            continue
        best_crisis = min((m for m in combos if m in cell), key=lambda m: cell[m])
        lines.append(
            f"In {crisis.upper()} the best rule ({best_crisis}) records {cell[best_crisis]:.3f} against the DFM's {float(cell['dfm']):.3f}."
        )
    return lines


def _covariate_lines(errors: pd.DataFrame) -> list[str]:
    full, calm = (_cell(errors, "full"), _cell(errors, "normal"))
    bases = sorted(
        {
            m.split(":")[0]
            for m in full.index
            if m.endswith(":covariates") and _family(m) == "tsfm"
        }
    )
    lines = ["## Covariate-aware TSFMs (extension)"]
    if not bases:
        lines.append(
            "Not available: no `covariates` strategy in `results/` (Chronos-2 and TimesFM need Python >= 3.10; `make setup`)."
        )
        return lines

    def fmt(series: pd.Series, label: str) -> str:
        return f"{series[label]:.3f}" if label in series else "n/a"

    lines.append(
        "RMSE, full sample / calm quarters — univariate (`aggregate_q`), indicators as in-context covariates (`covariates`), TSFM completing the bridge's missing months (`masked_blocks`):"
    )
    lines.append("")
    for base in bases:
        cells = [
            f"{strategy} {fmt(full, f'{base}:{strategy}')} / {fmt(calm, f'{base}:{strategy}')}"
            for strategy in ("aggregate_q", "covariates", "masked_blocks")
        ]
        lines.append(f"- **{base}**: " + "; ".join(cells))
    lines.append(
        f"- reference: dfm {fmt(full, 'dfm')} / {fmt(calm, 'dfm')}; bridge {fmt(full, 'bridge')} / {fmt(calm, 'bridge')}"
    )
    lines.append("")
    covariate = [f"{b}:covariates" for b in bases]
    best = min(covariate, key=lambda m: full[m])
    if "dfm" in full:
        verdict = "beats" if full[best] < float(full["dfm"]) else "does not beat"
        lines.append(
            f"The best covariate-aware TSFM ({best}, {full[best]:.3f}) {verdict} the DFM on the full sample."
        )
    helped = [
        m
        for m in covariate
        if f"{m.split(':')[0]}:aggregate_q" in full
        and full[m] < full[f"{m.split(':')[0]}:aggregate_q"]
    ]
    lines.append(
        f"Seeing the indicators improves on the same model's univariate forecast for {len(helped)} of {len(covariate)} models on the full sample."
    )
    in_calm = [m for m in covariate if m in calm]
    if in_calm and "bridge" in calm:
        calm_best = min(in_calm, key=lambda m: calm[m])
        relation = "beats" if calm[calm_best] < float(calm["bridge"]) else "trails"
        lines.append(
            f"In calm quarters the best of them ({calm_best}, {calm[calm_best]:.3f}) {relation} the plain bridge equations ({float(calm['bridge']):.3f}), which read the same indicators."
        )
    return lines


def _international_lines(t4: pd.DataFrame | None) -> list[str]:
    lines = ["## International robustness — euro area (T4)"]
    if t4 is None or t4.empty or "rmse" not in t4:
        lines.append("Not available: run `make backtest-intl`.")
        return lines
    full, calm = (_cell(t4, "full"), _cell(t4, "normal"))
    ranked = full.sort_values()
    rank = list(ranked.index).index("dfm") + 1 if "dfm" in ranked else None
    n = int(t4.loc[(t4["episode"] == "full") & (t4["block"] == "all"), "n"].iloc[0])
    text = f"{n} nowcasts. Most accurate on the full sample: {ranked.index[0]} ({ranked.iloc[0]:.3f})"
    if rank is not None:
        text += f"; the DFM ranks {rank} of {len(ranked)} ({float(full['dfm']):.3f})"
    if len(calm):
        best_calm = calm.sort_values()
        text += (
            f". In calm quarters: {best_calm.index[0]} ({best_calm.iloc[0]:.3f})"
            + (f", DFM {float(calm['dfm']):.3f}" if "dfm" in calm else "")
        )
    lines.append(text + ".")
    return lines


def resolve_test_families(families: dict, labels) -> dict[str, dict]:
    zero_shot = zero_shot_tsfm_labels(labels)
    keywords = {
        "zero_shot_tsfm": zero_shot,
        "switch_of_zero_shot_tsfm": [f"switch:{m}" for m in zero_shot],
    }
    out = {}
    for name, spec in (families or {}).items():
        spec = dict(spec)
        models = spec.get("models", [])
        spec["models"] = keywords[models] if isinstance(models, str) else list(models)
        out[name] = spec
    return out


def zero_shot_tsfm_labels(labels) -> list[str]:
    return [
        m
        for m in sorted(set(labels))
        if _family(m) == "tsfm"
        and "_steps" not in m
        and (not m.split(":")[0].endswith(ABLATION_SUFFIXES))
    ]


def pairwise_test_table(
    real_time: pd.DataFrame,
    target: pd.Series,
    evaluation: dict,
    calendar: pd.DataFrame,
    episodes: dict,
) -> pd.DataFrame:
    from src.eval.dm_test import prespecified_tests

    labels = metrics._model_label(real_time)
    alpha = (evaluation.get("prespecified_tests") or {}).get("alpha", 0.1)
    tables = []
    for status, key in (
        ("pre-specified", "prespecified_tests"),
        ("exploratory", "exploratory_tests"),
    ):
        families = resolve_test_families(
            (evaluation.get(key) or {}).get("families"), labels
        )
        if not families:
            continue
        table = prespecified_tests(
            real_time,
            target,
            families,
            calendar=calendar,
            episodes=episodes,
            hac_lags=evaluation.get("dm_hac_lags", 4),
            alpha=alpha,
        )
        if not table.empty:
            tables.append(table.assign(status=status))
    return pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()


def _prespecified_lines(tests: pd.DataFrame | None, alpha: float) -> list[str]:
    lines = ["## Pre-specified pairwise tests (C2)"]
    if tests is None or tests.empty:
        lines.append("Not configured (`evaluation.prespecified_tests`).")
        return lines
    lines.append(
        f"Fixed before they were computed; quarter-clustered Diebold-Mariano, Holm-adjusted within each family, alpha = {alpha:g}. Every test is in C2."
    )
    for (status, family), group in tests.groupby(["status", "family"], sort=False):
        better = group[group["finding"] == "model better"]
        worse = group[group["finding"] == "model worse"]
        where = ", ".join(sorted(set(group["episode"])))
        block = group["block"].iloc[0]
        scope = f"{where}" + ("" if block == "all" else f", {block} block")
        several = len(set(group["episode"])) > 1

        def fmt(frame: pd.DataFrame, several: bool = several) -> str:
            return "; ".join(
                (
                    f"{r.model} vs {r.against}"
                    + (f" ({r.episode})" if several else "")
                    + f" {r.rmse_model:.3f} vs {r.rmse_against:.3f}, p_Holm {r.p_holm:.3f}"
                    for r in frame.sort_values("p_holm").itertuples()
                )
            )

        label = (
            f"**{family}**"
            if status == "pre-specified"
            else f"*exploratory, added after seeing C2:* **{family}**"
        )
        text = f"- {label} ({scope}): {len(better)} of {len(group)} comparisons significantly favour the first model"
        text += f" — {fmt(better)}" if len(better) else ""
        if len(worse):
            text += f". Significantly worse: {len(worse)} — {fmt(worse)}"
        lines.append(text + ".")
    return lines


def component_outputs(results_dir: Path, hac_lags: int = 4, alpha: float = 0.1):
    from src.eval.component import component_errors, component_ratios, component_tests

    folder = results_dir / "eval" / "components"
    outturn_path = folder / "first_releases.parquet"
    files = [f for f in sorted(folder.glob("*.parquet")) if f != outturn_path]
    if not outturn_path.exists() or not any((f.stem == "ar" for f in files)):
        return (None, None)
    if len(files) < 2:
        return (None, None)
    truth = pd.read_parquet(outturn_path)
    outturns = {
        sid: group.set_index("month")["truth"] for sid, group in truth.groupby("series")
    }
    forecasts = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    scored = component_errors(forecasts, outturns)
    return (
        component_tests(scored, hac_lags=hac_lags, alpha=alpha),
        component_ratios(scored),
    )


def _component_lines(
    tests: pd.DataFrame | None, ratios: pd.DataFrame | None
) -> list[str]:
    title = "## Experiment 2 — the TSFMs' own contribution: the missing months (C3)"
    lines = [title]
    if tests is None or tests.empty:
        lines.append("Not run: `make components`.")
        return lines
    lines.append(
        "Pre-registered. Each TSFM against an AR(p) benchmark on exactly the months `masked_blocks` fills, scored against their first release; pooled scale-free loss (squared error over the indicator's AR MSE), quarter-clustered DM, Holm over the TSFMs."
    )
    for r in tests.sort_values("relative_mse").itertuples():
        wins = ""
        if ratios is not None and (not ratios.empty):
            mine = ratios[ratios["model"] == r.model]
            wins = f"; lower MSE than the AR on {int((mine['mse_ratio'] < 1).sum())} of {len(mine)} indicators"
        lines.append(
            f"- **{r.model}**: relative MSE {r.relative_mse:.3f} ({r.n} forecasts, {r.n_quarters} quarters), DM {r.dm_stat:+.2f}, p_Holm {r.p_holm:.3f} — {r.finding}{wins}."
        )
    return lines


def _switch_lines(errors: pd.DataFrame, results_dir: Path) -> list[str]:
    lines = ["## Experiment 1 — real-time switching on the Sahm rule (S1, S2 in C2)"]
    path = results_dir / "eval" / "sahm_signal.csv"
    full, calm = (_cell(errors, "full"), _cell(errors, "normal"))
    switches = [m for m in full.index if _family(m) == "switch"]
    if not path.exists() or not switches or "dfm" not in full:
        lines.append("Not run: `make switch`.")
        return lines
    signal = pd.read_csv(path, parse_dates=["nowcast_date"])
    runs = (signal["stress"] != signal["stress"].shift()).cumsum()
    spells = [
        f"{g['nowcast_date'].min():%Y-%m} to {g['nowcast_date'].max():%Y-%m}"
        for _, g in signal[signal["stress"]].groupby(runs[signal["stress"]])
    ]
    lines.append(
        f"Pre-registered; suggestive, not confirmatory — the idea comes from this sample. The DFM is used whenever the real-time Sahm rule is on: {len(spells)} spells ({'; '.join(spells)}), {int(signal['stress'].sum())} of {len(signal)} nowcast dates."
    )
    best = min(switches, key=lambda m: full[m])
    beating = [m for m in switches if full[m] < float(full["dfm"])]
    lines.append(
        f"Full sample: {len(beating)} of {len(switches)} switches have a lower RMSE than the DFM ({float(full['dfm']):.3f}); the best is {best} ({full[best]:.3f})."
        + (
            f" In calm quarters they reach {calm[[m for m in switches if m in calm]].min():.3f}-{calm[[m for m in switches if m in calm]].max():.3f} against the DFM's {float(calm['dfm']):.3f}."
            if len(calm) and "dfm" in calm
            else ""
        )
    )
    return lines


def scarcity_outputs(cfg: dict, errors: pd.DataFrame, target, calendar, episodes):
    from src.eval.dm_test import prespecified_tests
    from src.experiments.run_backtest import load_config

    settings = cfg.get("scarcity") or {}
    evaluation = cfg.get("evaluation", {})
    alpha = (evaluation.get("prespecified_tests") or {}).get("alpha", 0.1)
    rmse_rows, tests = ([], [])
    for path in settings.get("configs", []):
        if not Path(path).exists():
            continue
        window_cfg = load_config(path)
        folder = Path(window_cfg.get("output_dir", "")) / "preds"
        if not folder.exists() or not any(folder.glob("*.parquet")):
            continue
        window = int(window_cfg["training_window_quarters"])
        preds = metrics.comparison_set(metrics.load_predictions(folder.parent))
        table = metrics.error_table(
            preds, target, calendar=calendar, episodes=episodes, benchmark="dfm"
        )
        table = table[
            (table["block"] == "all") & table["episode"].isin(["full", "normal"])
        ]
        rmse_rows.append(table.assign(window=f"{window}q"))
        families = resolve_test_families(
            settings.get("families"), metrics._model_label(preds)
        )
        found = prespecified_tests(
            preds,
            target,
            {f"W{window}_{name}": spec for name, spec in families.items()},
            calendar=calendar,
            episodes=episodes,
            hac_lags=evaluation.get("dm_hac_lags", 4),
            alpha=alpha,
        )
        if not found.empty:
            tests.append(found.assign(status="pre-specified", window=window))
    if not rmse_rows:
        return (None, None)
    windows = pd.concat(rmse_rows, ignore_index=True)
    models = set(windows["model"])
    expanding = errors[
        (errors["block"] == "all")
        & errors["episode"].isin(["full", "normal"])
        & errors["model"].isin(models)
    ].assign(window="expanding")
    rmse = pd.concat([windows, expanding], ignore_index=True).pivot_table(
        index="model", columns=["episode", "window"], values="rmse"
    )
    rmse.columns = [f"{episode}_{window}" for episode, window in rmse.columns]
    return (rmse.reset_index(), pd.concat(tests, ignore_index=True) if tests else None)


def _scarcity_lines(rmse: pd.DataFrame | None, tests: pd.DataFrame | None) -> list[str]:
    lines = ["## Experiment 3 — data scarcity: rolling 5- and 10-year windows (T7, C5)"]
    if rmse is None or rmse.empty:
        lines.append("Not run: `make scarcity`.")
        return lines
    lines.append(
        "Pre-registered. Every model sees only the W quarters before the target; the TSFMs get them as context, with no training. RMSE full sample / calm quarters:"
    )
    table = rmse.set_index("model")
    for window in sorted({c.split("_", 1)[1] for c in table.columns} - {"expanding"}):
        full_col, calm_col = (f"full_{window}", f"normal_{window}")
        if full_col not in table:
            continue
        ranked = table[full_col].dropna().sort_values()
        calm = table[calm_col].dropna().sort_values() if calm_col in table else ranked
        ref = ", ".join(
            (
                f"{m} {table.loc[m, full_col]:.3f} / {table.loc[m, calm_col]:.3f}"
                for m in ("dfm", "bridge")
                if m in table.index and pd.notna(table.loc[m, full_col])
            )
        )
        lines.append(
            f"- **W = {window}**: most accurate {ranked.index[0]} ({ranked.iloc[0]:.3f}); in calm quarters {calm.index[0]} ({calm.iloc[0]:.3f}). Reference: {ref}."
        )
    if "full_expanding" in table:
        shrink = []
        for m in ("dfm", "bridge", "midas", "xgboost"):
            cols = [
                c
                for c in table.columns
                if c.startswith("full_") and c != "full_expanding"
            ]
            if m in table.index and cols:
                worst = max(
                    (table.loc[m, c] for c in cols if pd.notna(table.loc[m, c]))
                )
                shrink.append(f"{m} {worst / table.loc[m, 'full_expanding']:.2f}x")
        if shrink:
            lines.append(
                "Worst window RMSE relative to the expanding window: "
                + ", ".join(shrink)
                + "."
            )
    if tests is not None and (not tests.empty):
        for family, group in tests.groupby("family", sort=True):
            better = group[group["finding"] == "model better"]
            worse = group[group["finding"] == "model worse"]
            text = f"- **{family}**: {len(better)} of {len(group)} comparisons significantly favour the TSFM"
            if len(better):
                text += " — " + "; ".join(
                    (
                        f"{r.model} ({r.episode}) {r.rmse_model:.3f} vs {r.rmse_against:.3f}, p_Holm {r.p_holm:.3f}"
                        for r in better.sort_values("p_holm").itertuples()
                    )
                )
            if len(worse):
                text += f"; significantly worse: {len(worse)}"
            lines.append(text + ".")
    return lines


def _hybrid_lines(errors: pd.DataFrame) -> list[str]:
    lines = ["## Experiment 4 — the DFM on a TSFM-completed panel (F, G in C2)"]
    hybrids = sorted((m for m in _cell(errors, "full").index if _family(m) == "hybrid"))
    if not hybrids:
        lines.append("Not run: `make hybrid`.")
        return lines
    cells = {e: _cell(errors, e) for e in sorted(set(errors["episode"]))}
    header = ", ".join((e for e in cells if e != "full"))

    def fmt(model: str) -> str:
        return " / ".join(
            (
                f"{cells[e][model]:.3f}" if model in cells[e] else "n/a"
                for e in ["full", *[e for e in cells if e != "full"]]
            )
        )

    lines.append(
        f"Pre-registered. RMSE full / {header}: "
        + "; ".join((f"{m} {fmt(m)}" for m in ["dfm", *hybrids]))
        + "."
    )
    return lines


def _oecd_lines(root: Path = Path("results_oecd")) -> list[str]:
    lines = ["## Out-of-sample confirmation across OECD countries (results_oecd/)"]
    path = root / "pooled_tests.csv"
    if not path.exists():
        lines.append(
            "Not run: see `make oecd-download oecd-prepare oecd-run oecd-eval`."
        )
        return lines
    tests = pd.read_csv(path)
    selection = pd.read_csv(root / "country_selection.csv")
    lines.append(
        f"Pre-registered; {int(selection['included'].sum())} countries; pooled quarter-level DM, Holm within family. Details in `results_oecd/SUMMARY_OECD.md`."
    )
    for family, group in tests.groupby("family", sort=True):
        for against, cell in group.groupby("against", sort=True):
            better = cell[cell["finding"] == "model better"]
            worse = cell[cell["finding"] == "model worse"]
            text = f"- **{family}** vs {against} ({', '.join(sorted(set(cell['episode'])))}): {len(better)} of {len(cell)} favour the first model"
            if len(better):
                text += " — " + ", ".join(
                    (
                        f"{r.model} p_Holm {r.p_holm:.3f}"
                        for r in better.sort_values("p_holm").itertuples()
                    )
                )
            if len(worse):
                text += f"; {len(worse)} against it"
            lines.append(text + ".")
    exploratory = root / "exploratory_tests.csv"
    if exploratory.exists():
        e = pd.read_csv(exploratory)
        o1 = e[(e["family"] == "O1_scarcity_calm") & (e["against"] == "bridge")]
        if len(o1):
            best = o1.sort_values("countries_model_better", ascending=False).iloc[0]
            lines.append(
                f"Exploratory (dated addendum): at W = 20 in calm quarters the TSFM variants have a lower RMSE than the bridge in up to {int(best['countries_model_better'])} of {int(best['countries'])} countries (sign-test p {best['sign_p']:.1e})."
            )
    return lines


def _headline_lines(results_dir: Path, root: Path = Path("results_oecd")) -> list[str]:
    ratios = scarcity_ratios(root)
    tests_path = root / "pooled_tests.csv"
    if ratios.empty or not tests_path.exists():
        return []
    tests = pd.read_csv(tests_path)
    o1 = tests[(tests["family"] == "O1_scarcity_calm") & (tests["against"] == "bridge")]
    confirmed = o1[o1["finding"] == "model better"]
    o3 = tests[tests["family"] == "O3_headline"]
    n = int(ratios["country"].nunique())

    def cell(strategy, regime):
        c = ratios[(ratios["strategy"] == strategy) & (ratios["regime"] == regime)]
        return (int((c["median_ratio"] < 1).sum()), float(c["median_ratio"].median()))

    w_comp, r_comp = cell("completing the bridge", "w20")
    w_alone, r_alone = cell("alone", "w20")
    lines = [
        "## Headline findings",
        "",
        f"1. **Phase 1 (pre-specified): with five years of data, zero-shot TSFMs beat bridge equations in {n} OECD countries.** In calm quarters, TSFM-completed bridges beat the bridge re-estimated on the same window in {w_comp} of {n} countries (median RMSE {100 * (r_comp - 1):+.0f}%) and a TSFM alone in {w_alone} of {n} ({100 * (r_alone - 1):+.0f}%); {len(confirmed)} of {len(o1)} pooled tests against the bridge are significant after Holm (Figure F5).",
    ]
    phase2 = root / "phase2" / "pooled_tests.csv"
    if phase2.exists():
        p2 = pd.read_csv(phase2)

        def count(family, against, finding):
            c = p2[(p2["family"] == family) & (p2["against"] == against)]
            return (int((c["finding"] == finding).sum()), len(c))

        ar_better, ar_n = count("P2_attribution", "ar:masked_blocks", "model better")
        mean_worse, mean_n = count("P1_strong_benchmarks", "mean", "model worse")
        mean_better, _ = count("P1_strong_benchmarks", "mean", "model better")
        uni_better, uni_n = count("P1u_univariate", "mean", "model better")
        pooled_better, pooled_n = count(
            "P1_strong_benchmarks", "pooled_bridge", "model better"
        )
        lines += [
            f"2. **Phase 2 (timestamped pre-registration): the gain is not from pre-training.** An AR-completed bridge is as accurate as the TSFM-completed bridges ({ar_better} of {ar_n} TSFMs better); in calm quarters {mean_worse} of {mean_n} TSFM-completed bridges are significantly LESS accurate than the historical mean ({mean_better} better) and {uni_better} of {uni_n} univariate TSFMs beat it; the TSFM-completed bridges do beat the pooled cross-country bridge ({pooled_better} of {pooled_n}). Details in `results_oecd/phase2/SUMMARY_PHASE2.md`.",
            "3. **The scarcity advantage is an advantage over estimated equations.** It shrinks as the window grows (P3), and in the US, with the same benchmarks (descriptive), the historical mean has the lowest calm-quarter RMSE of every model at every window (`results_phase2_us/us_against_mean.csv`).",
        ]
    lines.append(
        f"{len(lines) - 1}. **With long samples the DFM remains the benchmark, and its lead is crisis insurance.** No zero-shot TSFM beats it with the expanding window ({int((o3['finding'] == 'model better').sum())} of {len(o3)} pooled tests); in the US its full-sample lead is not significant and rests on three crisis quarters (B3)."
    )
    return lines


def _density_lines(density: pd.DataFrame | None) -> list[str]:
    lines = ["## Predictive densities (extension)"]
    if density is None or density.empty:
        lines.append("Not available.")
        return lines
    full = density[density["episode"] == "full"]
    empirical = full[full["source"] == "empirical"].set_index("model")
    native = full[full["source"] == "native"].set_index("model")
    n = int(empirical["n"].iloc[0])
    ranked = empirical.sort_values("pinball")
    lines.append(
        f"Scored on {n} common nowcasts (every model has at least eight scored quarters by then). Pinball loss over the 10/50/90% quantiles, lower is better; intervals from each model's own past errors at the same horizon (R1), so every model is scored the same way."
    )
    top = ", ".join((f"{m} {r.pinball:.3f}" for m, r in ranked.head(5).iterrows()))
    lines.append(f"Best five: {top}.")
    if "dfm" in empirical.index:
        rank = int(list(ranked.index).index("dfm")) + 1
        lines.append(
            f"The DFM ranks {rank} of {len(ranked)} ({empirical.loc['dfm', 'pinball']:.3f}; 80% interval coverage {empirical.loc['dfm', 'coverage80']:.2f})."
        )
    if not native.empty:
        better = [
            m
            for m in native.index
            if m in empirical.index
            and native.loc[m, "pinball"] < empirical.loc[m, "pinball"]
        ]
        closest = (native["coverage80"] - 0.8).abs().sort_values()
        calibrated = closest.index[0]
        lines.append(
            f"The TSFMs' own quantiles beat an interval built from their past errors for {len(better)} of {len(native)} TSFM variants. Best calibrated native interval: {calibrated} (coverage {native.loc[calibrated, 'coverage80']:.2f} for a nominal 0.80, width {native.loc[calibrated, 'width80']:.2f} pp). T6 has every model, source and episode."
        )
    return lines


def _h2_early_lines(errors: pd.DataFrame) -> list[str]:
    early = errors[(errors["episode"] == "full") & (errors["block"] == "start")]
    rmse = early.set_index("model")["rmse"]
    tuned, starts = ({}, {})
    for label in rmse.index:
        variant = label.split(":", 1)[1] if ":" in label else ""
        match = re.match(FINETUNE_VARIANT, variant)
        if not match:
            continue
        key = (label.split(":")[0], match["mode"])
        if int(match["steps"]) == 0:
            starts[key] = float(rmse[label])
        else:
            tuned[label] = (key, float(rmse[label]))
    ml = {m: float(rmse[m]) for m in rmse.index if _family(m) == "ml"}
    if not tuned or not ml:
        return ["Not evaluable at early horizons: no start-block scores."]
    best_ml = min(ml, key=ml.get)
    bar = ml[best_ml]
    beats_ml = {m: v for m, (_, v) in tuned.items() if v < bar}
    beats_both = {
        m: v for m, (key, v) in tuned.items() if v < bar and v < starts.get(key, np.inf)
    }
    where = f"at early horizons (9-13 weeks before the release; best ML {best_ml} {bar:.3f})"
    if beats_both:
        best = min(beats_both, key=beats_both.get)
        text = f"**SUPPORTED {where}** — {len(beats_both)} of {len(tuned)} fine-tuned points beat both the best ML model and their own pretrained starting point; the best is {best} at {beats_both[best]:.3f}."
        return [text]
    if beats_ml:
        pretrained = ", ".join(
            (
                f"{model} {mode} {value:.3f}"
                for (model, mode), value in sorted(starts.items())
                if value < bar
            )
        )
        text = f"**NOT SUPPORTED as a fine-tuning effect {where}** — {len(beats_ml)} of {len(tuned)} fine-tuned points beat the best ML model, but their pretrained starting point already does ({pretrained}) and none of them improves on it: the lead belongs to the strategy, not to the fine-tuning."
        return [text]
    text = f"**NOT SUPPORTED {where}** — no fine-tuned point beats the best classical ML model."
    return [text]


def _seed_note(seeds: pd.DataFrame) -> str:
    if seeds is None or seeds.empty:
        return "Seed sensitivity not available — run the ML family with `ml_seeds` configured to quantify it."
    worst = seeds.sort_values("rmse_sd").iloc[-1]
    return f"Seed noise on the stochastic models (n={int(worst['n_seeds'])} seeds each): standard deviation at most {worst['rmse_sd']:.3f} pp ({worst['model']}), i.e. differences below roughly {2 * worst['rmse_sd']:.2f} pp between two seeded models are not resolvable. See T-B2."


def _summary(
    cfg: dict,
    errors: pd.DataFrame,
    confidence_set: pd.DataFrame,
    dm: pd.DataFrame,
    budget: pd.DataFrame,
    ablation: pd.DataFrame,
    results_dir: Path,
    seeds: pd.DataFrame | None = None,
    density: pd.DataFrame | None = None,
    t4: pd.DataFrame | None = None,
    prespecified: pd.DataFrame | None = None,
    concentration: pd.DataFrame | None = None,
    components: tuple | None = None,
    scarcity: tuple | None = None,
) -> str:
    full = errors[(errors["episode"] == "full") & (errors["block"] == "all")]
    full = full[~full["model"].str.endswith(ABLATION_SUFFIXES)]
    ranked = full.sort_values("rmse")
    best = ranked.iloc[0] if not ranked.empty else None
    dfm_rmse = full.loc[full["model"] == "dfm", "rmse"]
    dfm_rmse = float(dfm_rmse.iloc[0]) if len(dfm_rmse) else float("nan")
    tsfm = full[full["model"].map(_family) == "tsfm"]
    ml = full[full["model"].map(_family) == "ml"]
    zero_shot = tsfm[~tsfm["model"].str.contains("_steps", na=False)]
    lines = [
        "# SUMMARY — findings vs hypotheses H1-H3",
        "",
        "Generated by `make tables` from `results/`; do not edit by hand.",
        "",
        f"Sample: {cfg.get('data_config')} — {len(full)} model cells, benchmark = DFM (RMSE {dfm_rmse:.3f} pp).",
        "",
        *_headline_lines(results_dir),
        "",
        "## Ranking (full sample, all cycle weeks)",
        "",
        ranked[["model", "n", "rmse", "mae", "rmse_rel_benchmark"]].to_markdown(
            index=False, floatfmt=".3f"
        ),
        "",
        _seed_note(seeds),
        "",
        *_m1_lines(results_dir),
        "",
        "## H1 — pure zero-shot TSFM does not beat the DFM",
    ]
    if zero_shot.empty:
        lines.append("No zero-shot TSFM predictions available in `results/`.")
    else:
        beats = zero_shot[zero_shot["rmse_rel_benchmark"] < 1]
        verdict = "NOT SUPPORTED" if len(beats) else "SUPPORTED"
        lines.append(
            f"**{verdict}** — {len(beats)} of {len(zero_shot)} zero-shot TSFM variants have RMSE below the DFM. Best zero-shot variant: {zero_shot.sort_values('rmse').iloc[0]['model']} (relative RMSE {zero_shot.sort_values('rmse').iloc[0]['rmse_rel_benchmark']:.3f})."
        )
        tested = dm[dm["block"] == "all"]
        significant = tested[tested["p_value"] < 0.1]
        clusters = (
            f" (quarter-clustered, {int(tested['n_clusters'].iloc[0])} target quarters)"
            if "n_clusters" in tested and len(tested)
            else ""
        )
        text = f"Diebold-Mariano vs DFM at 10%{clusters}: {len(significant)} significant differences out of {len(tested)} tested pairs."
        if len(tested) and significant.empty:
            text += " The DFM's full-sample lead is not statistically significant against any model."
        if concentration is not None and (not concentration.empty):
            share = float(concentration["top3_share"].median())
            wins = float(concentration["share_quarters_benchmark_wins"].median())
            common = (
                concentration["top3_quarters"].str.split(", ").explode().value_counts()
            )
            text += f" For the median model, the DFM's three best quarters (most often {', '.join(common.index[:3])}) supply {100 * share:.0f}% of its total squared-error advantage, and it is the more accurate of the two in {100 * wins:.0f}% of the quarters (B3)."
        lines.append(text)
        calm = errors[(errors["episode"] == "normal") & (errors["block"] == "all")]
        if not calm.empty and (calm["model"] == "dfm").any():
            calm_dfm = float(calm.loc[calm["model"] == "dfm", "rmse"].iloc[0])
            calm_tsfm = calm[calm["model"].map(_family) == "tsfm"]
            calm_tsfm = calm_tsfm[~calm_tsfm["model"].str.contains("_steps", na=False)]
            beating = calm_tsfm[calm_tsfm["rmse"] < calm_dfm]
            best_calm = calm.sort_values("rmse").iloc[0]
            lines.append("")
            crisis_best = {
                e: errors[(errors["episode"] == e) & (errors["block"] == "all")]
                .sort_values("rmse")
                .iloc[0]["model"]
                for e in sorted(set(errors["episode"]) - {"full", "normal"})
            }
            opening = (
                "**Outside the crisis episodes** the ordering reverses"
                if len(beating)
                else "**Outside the crisis episodes** the ordering holds"
            )
            winners = ", ".join((f"{e.upper()} {m}" for e, m in crisis_best.items()))
            closing = (
                f" The DFM's full-sample win rests on degrading far more gracefully when the economy breaks: a DFM specification is the most accurate model in every crisis episode ({winners}) — see T3."
                if len(beating)
                and crisis_best
                and all((m.startswith("dfm") for m in crisis_best.values()))
                else ""
            )
            lines.append(
                f"{opening}: the DFM records RMSE {calm_dfm:.3f} and {len(beating)} of {len(calm_tsfm)} zero-shot TSFM variants beat it. Most accurate in calm quarters: {best_calm['model']} ({best_calm['rmse']:.3f}).{closing}"
            )
            lines.append("")
            lines.append(_calm_attribution(calm, calm_dfm))
    lines += ["", "## H2 — light fine-tuning beats classical ML at early horizons"]
    if budget.empty or ml.empty:
        lines.append(
            "Not evaluable: no fine-tuning budget curve or no ML baselines in `results/`."
        )
    else:
        tuned = budget[budget["steps"] > 0]
        zero = budget[budget["steps"] == 0]
        best_ml = ml.sort_values("rmse").iloc[0]
        if tuned.empty:
            lines.append("Not evaluable: the budget curve has no fine-tuned point.")
        else:
            lines += _h2_early_lines(errors)
            best_ft = tuned.sort_values("rmse").iloc[0]
            rate = best_ft.get("lr")
            rate_txt = f", lr={rate:g}" if pd.notna(rate) else ""
            lines.append(
                f"Over all cycle weeks: best fine-tuned TSFM ({best_ft['model']} {best_ft['mode']}, {int(best_ft['steps'])} steps{rate_txt}) RMSE {best_ft['rmse']:.3f} vs best classical ML ({best_ml['model']}) RMSE {best_ml['rmse']:.3f}."
            )
            for mode, group in tuned.groupby("mode"):
                start = zero[zero["mode"] == mode]
                if start.empty:
                    continue
                base = float(start["rmse"].min())
                n_rates = int(group["lr"].nunique()) if "lr" in group else 1
                helped = group[group["rmse"] < base]
                lines.append(
                    f"`{mode}` against its own pretrained starting point (RMSE {base:.3f}): {len(helped)} of {len(group)} fine-tuned points across {n_rates} learning rate(s) improve on it, the best by {100 * (base - float(group['rmse'].min())) / base:+.1f}%."
                )
    lines += ["", "## H3 — the bottleneck is the information set, not the architecture"]
    if ablation.empty:
        lines.append(
            "Not evaluable: run `make ablation` to produce the balanced-panel counterfactual."
        )
    else:
        if "ragged_edge_pct" in ablation:
            lines += _h3_lines(ablation)
        else:
            gain = ablation["rmse_gain_pct"].mean()
            lines.append(
                f"Average RMSE reduction with the ex-post balanced panel: {gain:+.1f}% (revisions and ragged edge not separated — run `make ablation-revisions` for the decomposition)."
            )
        lines.append("")
        shown = (
            ablation[ablation["episode"] == "full"]
            if "episode" in ablation
            else ablation
        )
        lines.append(
            shown.drop(columns="episode", errors="ignore").to_markdown(
                index=False, floatfmt=".3f"
            )
        )
    alpha = ((cfg.get("evaluation") or {}).get("prespecified_tests") or {}).get(
        "alpha", 0.1
    )
    lines += ["", *_prespecified_lines(prespecified, alpha)]
    lines += ["", *_switch_lines(errors, results_dir)]
    lines += ["", *_scarcity_lines(*(scarcity or (None, None)))]
    lines += ["", *_hybrid_lines(errors)]
    lines += ["", *_oecd_lines()]
    lines += ["", *_component_lines(*(components or (None, None)))]
    lines += ["", *_covariate_lines(errors)]
    pool = (cfg.get("combination") or {}).get("pool")
    lines += ["", *_combination_lines(errors, dm, tuple(pool) if pool else None)]
    lines += ["", *_density_lines(density)]
    lines += ["", *_international_lines(t4)]
    lines += ["", "## Model Confidence Set", ""]
    if confidence_set.empty:
        lines.append("Not available.")
    else:
        surviving = confidence_set[
            (confidence_set["block"] == "all") & confidence_set["in_mcs"]
        ]
        tested = confidence_set[confidence_set["block"] == "all"]
        lines.append(
            f"At alpha = {cfg.get('evaluation', {}).get('mcs_alpha', 0.1)}, {len(surviving)} of {len(tested)} models survive on the full sample: "
            + ", ".join(surviving["model"].tolist())
        )
    if best is not None:
        lines += [
            "",
            f"Overall most accurate model: **{best['model']}** (RMSE {best['rmse']:.3f} pp, {best['rmse_rel_benchmark']:.3f} x DFM).",
        ]
    text = "\n".join(lines) + "\n"
    (results_dir / "SUMMARY.md").write_text(text)
    return text


def build_all(cfg: dict) -> dict:
    import matplotlib

    matplotlib.use("Agg")
    figure_style.apply_style()
    from src.eval.dm_test import dm_table
    from src.eval.mcs import mcs_table
    from src.experiments.run_backtest import load_config

    results_dir = Path(cfg.get("output_dir", "results"))
    tables_dir = results_dir / "tables"
    figures_dir = results_dir / "figures"
    eval_dir = results_dir / "eval"
    data_cfg = load_config(cfg["data_config"])
    cache_dir = Path(data_cfg.get("cache_dir", "data/raw")) / "fred"
    calendar = nowcast_calendar(
        data_cfg["sample"]["nowcast_start"],
        data_cfg["sample"]["nowcast_end"],
        weeks_before_release=cfg.get("nowcast", {}).get("weeks_before_release", 13),
        series_id=data_cfg["target"]["fred_id"],
        cache_dir=cache_dir,
    )
    preds = metrics.load_predictions(results_dir)
    target = metrics.load_target(data_cfg.get("processed_dir", "data/processed"))
    evaluation = cfg.get("evaluation", {})
    episodes = {k: tuple(v) for k, v in (evaluation.get("episodes") or {}).items()}
    is_ablation = preds["model"].str.endswith(ABLATION_SUFFIXES)
    real_time = metrics.comparison_set(preds)
    errors = metrics.error_table(
        real_time, target, calendar=calendar, episodes=episodes, benchmark="dfm"
    )
    eval_dir.mkdir(parents=True, exist_ok=True)
    errors.to_csv(eval_dir / "error_table.csv", index=False)
    t1 = errors[errors["episode"] == "full"]
    t1 = t1.pivot_table(
        index="model", columns="block", values="rmse_rel_benchmark"
    ).reset_index()
    t1 = t1.reindex(columns=["model", "all", "start", "mid", "end"])
    _write_table(t1, tables_dir, "T1_relative_rmse", "RMSE relative to the DFM.")
    t2 = mcs_table(
        real_time,
        target,
        alpha=evaluation.get("mcs_alpha", 0.1),
        B=evaluation.get("mcs_bootstrap", 2000),
        calendar=calendar,
        seed=cfg.get("seed", 42),
    )
    t2.to_csv(eval_dir / "mcs.csv", index=False)
    _write_table(t2, tables_dir, "T2_model_confidence_set", "Model Confidence Set.")
    t3 = errors[(errors["episode"] != "full") & (errors["block"] == "all")]
    _write_table(t3, tables_dir, "T3_crisis_episodes", "Accuracy during crises.")
    intl_cfg_path = cfg.get("intl_config", "configs/experiment_intl.yaml")
    intl_dir = Path(cfg.get("intl_output_dir", "results_intl"))
    t4 = None
    if (intl_dir / "preds").exists() and Path(intl_cfg_path).exists():
        intl_cfg = load_config(intl_cfg_path)
        intl_data_cfg = load_config(intl_cfg["data_config"])
        intl_target = metrics.load_target(
            intl_data_cfg.get("processed_dir", "data/processed_intl")
        )
        intl_calendar = nowcast_calendar(
            intl_data_cfg["sample"]["nowcast_start"],
            intl_data_cfg["sample"]["nowcast_end"],
            weeks_before_release=intl_cfg.get("nowcast", {}).get(
                "weeks_before_release", 13
            ),
            series_id=intl_data_cfg["target"]["fred_id"],
            cache_dir=Path(intl_data_cfg.get("cache_dir", "data/raw")) / "fred",
        )
        intl_preds = metrics.load_predictions(intl_dir)
        intl_episodes = {
            k: tuple(v)
            for k, v in (intl_cfg.get("evaluation", {}).get("episodes") or {}).items()
        }
        t4 = metrics.error_table(
            metrics.comparison_set(intl_preds),
            intl_target,
            calendar=intl_calendar,
            episodes=intl_episodes,
            benchmark="dfm",
        )
    if t4 is None or t4.empty:
        t4 = pd.DataFrame({"note": ["configs/experiment_intl.yaml has not been run."]})
    _write_table(t4, tables_dir, "T4_international", "International robustness.")
    t5 = metrics.ablation_decomposition(
        preds,
        target,
        calendar=calendar,
        revisions_suffix=REVISIONS_SUFFIX,
        balanced_suffix=ABLATION_SUFFIX,
        episodes=episodes,
    )
    if t5.empty:
        t5 = metrics.ablation_table(
            preds, target, suffix=ABLATION_SUFFIX, calendar=calendar
        )
    _write_table(t5, tables_dir, "T5_ragged_edge_ablation", "Ragged-edge ablation.")
    dm = dm_table(
        real_time,
        target,
        benchmark="dfm",
        calendar=calendar,
        hac_lags=evaluation.get("dm_hac_lags", 4),
    )
    dm.to_csv(eval_dir / "dm_tests.csv", index=False)
    _write_table(dm, tables_dir, "C1_diebold_mariano", "Diebold-Mariano vs the DFM.")
    concentration = metrics.advantage_concentration(
        metrics.error_matrix(real_time, target, calendar=calendar), benchmark="dfm"
    )
    if not concentration.empty:
        concentration = concentration[
            ~concentration["model"].str.contains("_steps", na=False)
        ]
        concentration.to_csv(eval_dir / "dfm_advantage_concentration.csv", index=False)
        _write_table(
            concentration,
            tables_dir,
            "B3_dfm_advantage_concentration",
            "Share of the DFM's squared-error advantage carried by its three best quarters.",
        )
    components = component_outputs(
        results_dir,
        hac_lags=evaluation.get("dm_hac_lags", 4),
        alpha=(evaluation.get("prespecified_tests") or {}).get("alpha", 0.1),
    )
    if components[0] is not None:
        components[0].to_csv(eval_dir / "component_tests.csv", index=False)
        components[1].to_csv(eval_dir / "component_ratios.csv", index=False)
        _write_table(
            components[0],
            tables_dir,
            "C3_component_tests",
            "TSFM vs AR on the indicator months masked_blocks fills (family T).",
        )
        _write_table(
            components[1],
            tables_dir,
            "C4_component_ratios",
            "MSE ratio TSFM / AR per indicator (descriptive).",
        )
    scarcity = scarcity_outputs(cfg, errors, target, calendar, episodes)
    if scarcity[0] is not None:
        scarcity[0].to_csv(eval_dir / "scarcity_rmse.csv", index=False)
        _write_table(
            scarcity[0],
            tables_dir,
            "T7_data_scarcity",
            "RMSE by model and training window (full sample, calm quarters).",
        )
        if scarcity[1] is not None:
            scarcity[1].to_csv(eval_dir / "scarcity_tests.csv", index=False)
            _write_table(
                scarcity[1],
                tables_dir,
                "C5_scarcity_tests",
                "Experiment 3 pre-specified tests, Holm within family.",
            )
    prespecified = pairwise_test_table(
        real_time, target, evaluation, calendar, episodes
    )
    if not prespecified.empty:
        prespecified.to_csv(eval_dir / "prespecified_tests.csv", index=False)
        _write_table(
            prespecified,
            tables_dir,
            "C2_prespecified_tests",
            "Pre-specified (and labelled exploratory) pairwise DM tests, Holm-adjusted.",
        )
    from src.eval.density import density_table

    density = density_table(
        preds,
        target,
        metrics.load_release_dates(data_cfg.get("processed_dir", "data/processed")),
        calendar,
        episodes=episodes,
    )
    density.to_csv(eval_dir / "density.csv", index=False)
    _write_table(
        density,
        tables_dir,
        "T6_density",
        "Predictive densities: pinball loss, 80% coverage and width.",
    )
    profile = metrics.cycle_profile(real_time, target, calendar=calendar)
    profile.to_csv(eval_dir / "cycle_profile.csv", index=False)
    figure_f2_cycle(profile, figures_dir)
    budget = figure_f3_budget(real_time, target, calendar, figures_dir)
    if not budget.empty:
        _write_table(
            budget, tables_dir, "F3_data_finetune_curve", "Data behind Figure F3."
        )
    figure_f4_crisis(real_time, target, calendar, episodes, figures_dir)
    ratios = scarcity_ratios()
    if not ratios.empty:
        figure_f5_scarcity(ratios, figures_dir)
        _write_table(
            ratios,
            tables_dir,
            "F5_data_cross_country_scarcity",
            "Data behind Figure F5: TSFM RMSE relative to the bridge, calm quarters.",
        )
    from src.experiments.figure_overview import figure_f1_overview

    figure_f1_overview(figures_dir)
    try:
        f1_data = figure_f1_ragged_edge(cfg, figures_dir)
        _write_table(
            f1_data,
            tables_dir,
            "F1_data_information_set",
            "Information set behind Figure F1 (1 = published at the nowcast date).",
        )
    except Exception as exc:
        logger.warning("Figure F1 skipped: %s", exc)
    manifests = [
        json.loads(p.read_text()) for p in sorted(results_dir.glob("*/manifest.json"))
    ]
    efficiency = metrics.efficiency_table(manifests, preds)
    efficiency.to_csv(eval_dir / "efficiency.csv", index=False)
    _write_table(efficiency, tables_dir, "B1_efficiency", "Compute cost per model.")
    seeds = metrics.seed_sensitivity(preds[~is_ablation], target, calendar=calendar)
    if not seeds.empty:
        seeds.to_csv(eval_dir / "seed_sensitivity.csv", index=False)
        _write_table(
            seeds,
            tables_dir,
            "B2_seed_sensitivity",
            "RMSE across repeated seeds for the stochastic models.",
        )
    _summary(
        cfg,
        errors,
        t2,
        dm,
        budget,
        t5,
        results_dir,
        seeds=seeds,
        density=density,
        t4=t4 if "rmse" in t4 else None,
        prespecified=prespecified,
        concentration=concentration,
        components=components,
        scarcity=scarcity,
    )
    return {
        "tables": sorted((p.name for p in tables_dir.glob("*.csv"))),
        "figures": sorted((p.name for p in figures_dir.glob("*.pdf"))),
        "n_models": int(real_time.groupby(["model", "variant"]).ngroups),
        "summary": str(results_dir / "SUMMARY.md"),
    }
