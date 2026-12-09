from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from src.eval import metrics
from src.eval.dm_test import holm
from src.eval.pooled import pooled_family
from src.experiments import phase2
from src.experiments.outputs import zero_shot_tsfm_labels
from src.experiments.run_backtest import _calendar_for, _load_target, load_config


def apply_failure_rule(
    preds: pd.DataFrame,
    target: pd.Series,
    release_dates: pd.Series,
    window: int | None,
    train_start: pd.Timestamp,
    max_multiple: float = 10.0,
) -> pd.DataFrame:
    out = preds.copy()
    out["label"] = metrics._model_label(out)
    out = out.sort_values(["label", "target_quarter", "nowcast_date"]).reset_index(
        drop=True
    )
    released = pd.DataFrame({"y": target, "release": release_dates}).dropna()
    released = released.sort_values("release")
    running_max = released["y"].abs().cummax().to_numpy()
    release_times = released["release"].to_numpy()
    dates = out["nowcast_date"].to_numpy()
    position = np.searchsorted(release_times, dates, side="right") - 1
    bound = np.where(position >= 0, running_max[np.clip(position, 0, None)], np.inf)
    bound = max_multiple * bound
    yhat = out["yhat"].to_numpy(dtype=float)
    failed = ~np.isfinite(yhat) | (np.abs(yhat) > bound)
    out["replaced"] = failed
    if not failed.any():
        return out

    def window_mean(t: pd.Timestamp, quarter: pd.Timestamp) -> float:
        first = phase2._window_start(quarter, window, train_start)
        known = (
            (target.index < quarter)
            & (release_dates.reindex(target.index) <= t)
            & (target.index >= first)
        )
        values = target[known].dropna()
        return float(values.mean()) if len(values) else float("nan")

    fixed = yhat.copy()
    for i in np.flatnonzero(failed):
        row = out.iloc[i]
        value = np.nan
        j = i - 1
        while (
            j >= 0
            and out.at[j, "label"] == row["label"]
            and (out.at[j, "target_quarter"] == row["target_quarter"])
        ):
            if not failed[j]:
                value = fixed[j]
                break
            j -= 1
        if not np.isfinite(value):
            value = window_mean(row["nowcast_date"], row["target_quarter"])
        fixed[i] = value
    out["yhat"] = fixed
    return out


def _episode_table() -> dict:
    us = load_config("configs/experiment_us.yaml")
    return {k: tuple(v) for k, v in us["evaluation"]["episodes"].items()}


def load_errors(cfg: dict) -> tuple[dict, pd.DataFrame]:
    episodes = _episode_table()
    errors: dict[str, dict[str, pd.DataFrame]] = {}
    replaced_rows = []
    for window in cfg["windows"]:
        regime = phase2.regime_name(window)
        errors[regime] = {}
        for country in phase2.countries(cfg):
            exp = load_config(str(phase2.config_path(country, window)))
            data_cfg = load_config(exp["data_config"])
            folder = Path(exp["output_dir"])
            if not (folder / "preds").exists():
                continue
            preds = metrics.comparison_set(metrics.load_predictions(folder))
            target, releases = _load_target(Path(data_cfg["processed_dir"]))
            train_start = pd.Timestamp(
                data_cfg["sample"].get("train_start", "1900-01-01")
            )
            fixed = apply_failure_rule(
                preds,
                target,
                releases,
                window,
                train_start,
                float(cfg["failure_rule"]["max_multiple"]),
            )
            counts = fixed.groupby("label")["replaced"].agg(["sum", "size"])
            for label, row in counts.iterrows():
                replaced_rows.append(
                    {
                        "country": country,
                        "regime": regime,
                        "model": label,
                        "replaced": int(row["sum"]),
                        "n": int(row["size"]),
                    }
                )
            calendar = _calendar_for(exp, data_cfg)
            scored = metrics.attach_errors(
                fixed.drop(columns=["label", "replaced"]),
                target,
                calendar=calendar,
                episodes=episodes,
            )
            scored["label"] = metrics._model_label(scored)
            scored = scored[np.isfinite(scored["error"])]
            errors[regime][country] = scored[
                ["label", "nowcast_date", "target_quarter", "error", "episode"]
            ]
    return (errors, pd.DataFrame(replaced_rows))


def dfm_scale(cfg: dict) -> dict[str, float]:
    scale = {}
    episodes = _episode_table()
    for country in phase2.countries(cfg):
        exp = load_config(str(phase2.config_path(country, None)))
        data_cfg = load_config(exp["data_config"])
        preds = metrics.comparison_set(
            metrics.load_predictions(Path(exp["output_dir"]))
        )
        target, _ = _load_target(Path(data_cfg["processed_dir"]))
        scored = metrics.attach_errors(
            preds[preds["model"] == "dfm"],
            target,
            calendar=_calendar_for(exp, data_cfg),
            episodes=episodes,
        )
        errors = scored.loc[scored["variant"] == "", "error"]
        errors = errors[np.isfinite(errors)]
        scale[country] = float((errors**2).mean())
    return scale


def _resolve(cfg: dict, key, labels: set[str]) -> list[str]:
    if key == "zero_shot_tsfm":
        return zero_shot_tsfm_labels(labels)
    if isinstance(key, list):
        return [cfg[k] if k in cfg and isinstance(cfg[k], str) else k for k in key]
    return list(cfg[key])


def pooled_tests(
    cfg: dict, errors: dict, scale: dict, loss: str = "squared"
) -> pd.DataFrame:
    tables = []
    for family, spec in cfg["families"].items():
        regime = phase2.regime_name(spec["window"])
        pool = errors.get(regime, {})
        labels = (
            set().union(*[set(f["label"]) for f in pool.values()]) if pool else set()
        )
        resolved = {
            "models": _resolve(cfg, spec["models"], labels),
            "against": _resolve(cfg, spec["against"], labels),
            "episodes": spec["episodes"],
        }
        found = pooled_family(
            pool,
            family,
            resolved,
            scale,
            int(cfg["hac_lags"]),
            float(cfg["alpha"]),
            loss=loss,
        )
        if not found.empty:
            tables.append(found.assign(regime=regime))
    return pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()


def country_rmse(errors: dict) -> pd.DataFrame:
    rows = []
    for regime, pool in errors.items():
        for country, frame in pool.items():
            for episode in ["full", *sorted(set(frame["episode"]))]:
                cell = (
                    frame if episode == "full" else frame[frame["episode"] == episode]
                )
                for label, group in cell.groupby("label"):
                    rows.append(
                        {
                            "country": country,
                            "regime": regime,
                            "episode": episode,
                            "model": label,
                            "n": len(group),
                            "rmse": metrics.rmse(group["error"]),
                        }
                    )
    return pd.DataFrame(rows)


def dose_response(
    cfg: dict, rmse: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    spec = cfg["dose_response"]
    regimes = [phase2.regime_name(w) for w in cfg["windows"]]
    rank = {regime: i + 1 for i, regime in enumerate(regimes)}
    cell = rmse[rmse["episode"] == spec["episode"]]
    wide = cell.pivot_table(index=["country", "regime"], columns="model", values="rmse")
    ratio_rows, slope_rows = ([], [])
    for comparator in spec["comparators"]:
        for strategy in spec["strategies"]:
            models = [m for m in cfg[strategy] if m in wide.columns]
            if comparator not in wide.columns or not models:
                continue
            ratio = wide[models].div(wide[comparator], axis=0).median(axis=1)
            for (country, regime), value in ratio.items():
                ratio_rows.append(
                    {
                        "comparator": comparator,
                        "strategy": strategy,
                        "country": country,
                        "regime": regime,
                        "rank": rank[regime],
                        "ratio": float(value),
                    }
                )
            for country, series in ratio.groupby(level="country"):
                series = series.droplevel("country").reindex(regimes).dropna()
                if len(series) < len(regimes):
                    continue
                x = np.array([rank[r] for r in series.index], dtype=float)
                slope = float(np.polyfit(x, np.log(series.to_numpy()), 1)[0])
                slope_rows.append(
                    {
                        "comparator": comparator,
                        "strategy": strategy,
                        "country": country,
                        "slope": slope,
                    }
                )
    ratios, slopes = (pd.DataFrame(ratio_rows), pd.DataFrame(slope_rows))
    test_rows = []
    for (comparator, strategy), group in slopes.groupby(["comparator", "strategy"]):
        result = stats.wilcoxon(group["slope"], alternative="greater")
        summary = (
            ratios[(ratios.comparator == comparator) & (ratios.strategy == strategy)]
            .groupby("regime")["ratio"]
            .median()
            .reindex(regimes)
        )
        crossover = next((r for r in regimes if summary[r] >= 1), "beyond expanding")
        test_rows.append(
            {
                "family": "P3_dose_response",
                "comparator": comparator,
                "strategy": strategy,
                "n_countries": len(group),
                "median_slope": float(group["slope"].median()),
                "countries_positive": int((group["slope"] > 0).sum()),
                "wilcoxon_stat": float(result.statistic),
                "p_value": float(result.pvalue),
                "crossover": crossover,
            }
        )
    tests = pd.DataFrame(test_rows)
    if not tests.empty:
        tests["p_holm"] = holm(tests["p_value"])
        tests["finding"] = np.where(
            tests["p_holm"] < float(cfg["alpha"]), "slopes positive", "not significant"
        )
    table = (
        ratios.groupby(["comparator", "strategy", "regime", "rank"])["ratio"]
        .agg(median="median", below_one=lambda v: int((v < 1).sum()), countries="size")
        .reset_index()
        .sort_values(["comparator", "strategy", "rank"])
    )
    return (ratios.merge(slopes, how="left"), tests, table)


def descriptive_pairs(cfg: dict, rmse: pd.DataFrame) -> pd.DataFrame:
    pairs = []
    for models, against in (
        (cfg["completed"], [*cfg["benchmarks"], cfg["ar_completed"], "bridge", "dfm"]),
        (cfg["univariate"], [*cfg["benchmarks"], "bridge", "dfm"]),
    ):
        pairs += [(m, a) for m in models for a in against]
    rows = []
    wide = rmse.pivot_table(
        index=["regime", "episode", "country"], columns="model", values="rmse"
    )
    for (regime, episode), block in wide.groupby(level=["regime", "episode"]):
        if episode not in ("normal", "full"):
            continue
        for model, against in pairs:
            if model not in block or against not in block:
                continue
            ratio = (block[model] / block[against]).dropna()
            if ratio.empty:
                continue
            rows.append(
                {
                    "regime": regime,
                    "episode": episode,
                    "model": model,
                    "against": against,
                    "median_ratio": float(ratio.median()),
                    "countries_below_one": int((ratio < 1).sum()),
                    "countries": len(ratio),
                }
            )
    return pd.DataFrame(rows)


def deviation_from_mean(cfg: dict, regime: str = "w20") -> pd.DataFrame:
    episodes = _episode_table()
    models = [
        "bridge",
        "pooled_bridge",
        "ar:masked_blocks",
        *cfg["completed"],
        *cfg["univariate"],
    ]
    rows = []
    for country in phase2.countries(cfg):
        exp = load_config(
            str(
                phase2.config_path(
                    country, None if regime == "expanding" else int(regime[1:])
                )
            )
        )
        preds = metrics.load_predictions(Path(exp["output_dir"]))
        preds["label"] = metrics._model_label(preds)
        wide = preds.pivot_table(
            index=["nowcast_date", "target_quarter"], columns="label", values="yhat"
        )
        if "mean" not in wide:
            continue
        quarters = wide.index.get_level_values("target_quarter")
        calm = np.ones(len(wide), dtype=bool)
        for start, end in episodes.values():
            first = pd.Period(start, "Q").start_time
            last = pd.Period(end, "Q").start_time
            calm &= ~((quarters >= first) & (quarters <= last))
        cell = wide[calm]
        for model in models:
            if model not in cell:
                continue
            pair = cell[[model, "mean"]].dropna()
            rows.append(
                {
                    "country": country,
                    "regime": regime,
                    "model": model,
                    "sd_deviation_from_mean": float((pair[model] - pair["mean"]).std()),
                    "corr_with_mean": float(pair[model].corr(pair["mean"])),
                }
            )
    return pd.DataFrame(rows)


CHECKPOINT_UPLOADED = {
    "lagllama": "2024-02-07",
    "chronos": "2024-11-13",
    "timesfm": "2025-09-02",
    "chronos2": "2025-10-30",
}


def after_release(cfg: dict, errors: dict) -> pd.DataFrame:
    rows = []
    for regime, pool in errors.items():
        for family, uploaded in CHECKPOINT_UPLOADED.items():
            first = pd.Timestamp(uploaded)
            for strategy in ("masked_blocks", "aggregate_q"):
                model = f"{family}:{strategy}"
                parts = []
                for frame in pool.values():
                    cell = frame[
                        (frame["episode"] == "normal")
                        & (frame["target_quarter"] > first)
                        & frame["label"].isin([model, "mean", "bridge"])
                    ]
                    wide = cell.pivot_table(
                        index=["nowcast_date", "target_quarter"],
                        columns="label",
                        values="error",
                    )
                    if {model, "mean", "bridge"} <= set(wide.columns):
                        parts.append(wide[[model, "mean", "bridge"]].dropna())
                if not parts:
                    rows.append(
                        {"regime": regime, "model": model, "after": uploaded, "n": 0}
                    )
                    continue
                joint = pd.concat(parts)
                rmse = np.sqrt((joint**2).mean())
                rows.append(
                    {
                        "regime": regime,
                        "model": model,
                        "after": uploaded,
                        "n": len(joint),
                        "n_quarters": joint.index.get_level_values(1).nunique(),
                        "rmse": float(rmse[model]),
                        "ratio_to_mean": float(rmse[model] / rmse["mean"]),
                        "ratio_to_bridge": float(rmse[model] / rmse["bridge"]),
                    }
                )
    return pd.DataFrame(rows)


def evaluate() -> str:
    cfg = phase2.settings()
    out = Path(cfg["output_root"]) / "phase2"
    out.mkdir(parents=True, exist_ok=True)
    errors, replaced = load_errors(cfg)
    scale = dfm_scale(cfg)
    tests = pooled_tests(cfg, errors, scale)
    rmse = country_rmse(errors)
    ratios, dose_tests, dose_table = dose_response(cfg, rmse)
    pairs = descriptive_pairs(cfg, rmse)
    tests.to_csv(out / "pooled_tests.csv", index=False)
    scale_abs = {c: float(np.sqrt(v)) for c, v in scale.items()}
    pooled_tests(cfg, errors, scale_abs, loss="absolute").to_csv(
        out / "exploratory_absolute_loss.csv", index=False
    )
    rmse.to_csv(out / "country_rmse.csv", index=False)
    replaced.to_csv(out / "replaced_nowcasts.csv", index=False)
    ratios.to_csv(out / "dose_response_countries.csv", index=False)
    dose_tests.to_csv(out / "dose_response_tests.csv", index=False)
    dose_table.to_csv(out / "dose_response_table.csv", index=False)
    pairs.to_csv(out / "descriptive_pairs.csv", index=False)
    deviation_from_mean(cfg).to_csv(out / "deviation_from_mean.csv", index=False)
    after_release(cfg, errors).to_csv(out / "after_release.csv", index=False)
    lines = [
        "# SUMMARY_PHASE2 — stronger benchmarks, attribution, dose response",
        "",
        "Generated by `python -m src.experiments.phase2 evaluate`. Do not edit by hand.",
        "",
    ]
    total = replaced.groupby("model")[["replaced", "n"]].sum()
    hit = total[total["replaced"] > 0]
    lines += [
        "## Numerical-failure rule",
        f"{int(total['replaced'].sum())} of {int(total['n'].sum())} nowcasts replaced.",
        "",
        hit.to_markdown() if len(hit) else "No nowcast was replaced.",
        "",
    ]
    for family, group in tests.groupby("family", sort=True):
        better = (group["finding"] == "model better").sum()
        worse = (group["finding"] == "model worse").sum()
        lines += [
            f"## {family} ({group['regime'].iloc[0]})",
            f"{better} of {len(group)} pooled comparisons significantly favour the first model after Holm; {worse} significantly against it.",
            "",
            group[
                [
                    "model",
                    "against",
                    "n_countries",
                    "n_quarters",
                    "rel_mse_model",
                    "rel_mse_against",
                    "dm_stat",
                    "p_value",
                    "p_holm",
                    "finding",
                ]
            ].to_markdown(index=False, floatfmt=".3f"),
            "",
        ]
    lines += [
        "## P3 — dose response",
        "",
        dose_tests.to_markdown(index=False, floatfmt=".4f") if len(dose_tests) else "",
        "",
        dose_table.to_markdown(index=False, floatfmt=".3f") if len(dose_table) else "",
        "",
    ]
    (out / "SUMMARY_PHASE2.md").write_text("\n".join(lines) + "\n")
    return str(out / "SUMMARY_PHASE2.md")
