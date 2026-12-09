from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd

PRED_COLUMNS = ["nowcast_date", "target_quarter", "yhat", "model", "variant", "run_id"]
CYCLE_BLOCKS = {"start": (9, 13), "mid": (5, 8), "end": (1, 4)}


def rmse(e: pd.Series) -> float:
    values = np.asarray(e, dtype=float)
    values = values[np.isfinite(values)]
    return float(np.sqrt(np.mean(values**2))) if len(values) else float("nan")


def mae(e: pd.Series) -> float:
    values = np.asarray(e, dtype=float)
    values = values[np.isfinite(values)]
    return float(np.mean(np.abs(values))) if len(values) else float("nan")


def load_predictions(results_dir: Path | str = "results") -> pd.DataFrame:
    preds_dir = Path(results_dir) / "preds"
    frames = [pd.read_parquet(p) for p in sorted(preds_dir.glob("*.parquet"))]
    if not frames:
        raise RuntimeError(f"No predictions found under {preds_dir}")
    preds = pd.concat(frames, ignore_index=True)
    preds["nowcast_date"] = pd.to_datetime(preds["nowcast_date"])
    preds["target_quarter"] = pd.to_datetime(preds["target_quarter"])
    preds["variant"] = preds["variant"].fillna("")
    return preds


def load_target(processed_dir: Path | str = "data/processed") -> pd.Series:
    df = pd.read_csv(
        Path(processed_dir) / "target_second_release.csv",
        index_col="obs_date",
        parse_dates=["obs_date"],
    )
    return df["gdp_growth_qoq_saar"]


def load_release_dates(processed_dir: Path | str = "data/processed") -> pd.Series:
    df = pd.read_csv(
        Path(processed_dir) / "target_second_release.csv",
        index_col="obs_date",
        parse_dates=["obs_date", "second_release_vintage"],
    )
    return df["second_release_vintage"]


def cycle_block(weeks_to_release: pd.Series) -> pd.Series:
    out = pd.Series("other", index=weeks_to_release.index, dtype=object)
    for label, (low, high) in CYCLE_BLOCKS.items():
        out[(weeks_to_release >= low) & (weeks_to_release <= high)] = label
    return out


def attach_errors(
    preds: pd.DataFrame,
    target: pd.Series,
    calendar: pd.DataFrame | None = None,
    episodes: dict[str, tuple[str, str]] | None = None,
) -> pd.DataFrame:
    out = preds.copy()
    out["y"] = out["target_quarter"].map(target)
    out["error"] = out["yhat"] - out["y"]
    if calendar is not None and (not calendar.empty):
        release = (
            calendar.drop_duplicates("target_quarter")
            .set_index("target_quarter")["release_date"]
            .astype("datetime64[ns]")
        )
        release_per_row = out["target_quarter"].map(release)
    else:
        release_per_row = out.groupby("target_quarter")["nowcast_date"].transform("max")
    days = (release_per_row - out["nowcast_date"]).dt.days
    out["weeks_to_release"] = np.ceil(days / 7).astype("Int64")
    out["block"] = cycle_block(out["weeks_to_release"])
    out["episode"] = "normal"
    for name, (start, end) in (episodes or {}).items():
        span = (out["target_quarter"] >= pd.Period(start, freq="Q").start_time) & (
            out["target_quarter"] <= pd.Period(end, freq="Q").start_time
        )
        out.loc[span, "episode"] = name
    return out


def _model_label(frame: pd.DataFrame) -> pd.Series:
    variant = frame["variant"].fillna("")
    return np.where(variant == "", frame["model"], frame["model"] + ":" + variant)


ABLATION_SUFFIXES = ("_balanced_panel", "_final_vintage")
SEED_PREFIX = "seed"


def comparison_set(preds: pd.DataFrame) -> pd.DataFrame:
    is_ablation = preds["model"].str.endswith(ABLATION_SUFFIXES)
    is_extra_seed = preds["variant"].fillna("").str.startswith(SEED_PREFIX)
    return preds[~is_ablation & ~is_extra_seed]


def common_sample(scored: pd.DataFrame) -> pd.DataFrame:
    if scored.empty:
        return scored
    counts = scored.groupby("nowcast_date")["label"].nunique()
    complete = counts[counts == scored["label"].nunique()].index
    return scored[scored["nowcast_date"].isin(complete)]


def error_table(
    preds: pd.DataFrame,
    target: pd.Series,
    calendar: pd.DataFrame | None = None,
    episodes: dict[str, tuple[str, str]] | None = None,
    benchmark: str = "dfm",
    restrict_common_sample: bool = True,
) -> pd.DataFrame:
    scored = attach_errors(preds, target, calendar=calendar, episodes=episodes)
    scored["label"] = _model_label(scored)
    scored = scored[scored["error"].notna()]
    if restrict_common_sample:
        scored = common_sample(scored)
    rows = []
    episode_names = ["full"] + sorted(set(scored["episode"]))
    for episode in episode_names:
        subset = scored if episode == "full" else scored[scored["episode"] == episode]
        for block in ["all", "start", "mid", "end"]:
            cell = subset if block == "all" else subset[subset["block"] == block]
            for label, group in cell.groupby("label"):
                rows.append(
                    {
                        "episode": episode,
                        "block": block,
                        "model": label,
                        "n": len(group),
                        "rmse": rmse(group["error"]),
                        "mae": mae(group["error"]),
                    }
                )
    table = pd.DataFrame(rows)
    if table.empty:
        return table
    base = (
        table[table["model"] == benchmark]
        .set_index(["episode", "block"])["rmse"]
        .to_dict()
    )
    table["rmse_rel_benchmark"] = [
        (
            row.rmse / base[row.episode, row.block]
            if base.get((row.episode, row.block))
            else float("nan")
        )
        for row in table.itertuples()
    ]
    return table.sort_values(["episode", "block", "rmse"]).reset_index(drop=True)


def cycle_profile(
    preds: pd.DataFrame, target: pd.Series, calendar: pd.DataFrame | None = None
) -> pd.DataFrame:
    scored = attach_errors(preds, target, calendar=calendar)
    scored["label"] = _model_label(scored)
    scored = scored[scored["error"].notna()]
    grouped = scored.groupby(["label", "weeks_to_release"])["error"]
    out = grouped.apply(rmse).rename("rmse").reset_index()
    out["n"] = grouped.size().reset_index(drop=True)
    return out.rename(columns={"label": "model"}).sort_values(
        ["model", "weeks_to_release"]
    )


def error_matrix(
    preds: pd.DataFrame,
    target: pd.Series,
    block: str | None = None,
    calendar: pd.DataFrame | None = None,
) -> pd.DataFrame:
    scored = attach_errors(preds, target, calendar=calendar)
    scored["label"] = _model_label(scored)
    if block:
        scored = scored[scored["block"] == block]
    scored = scored[scored["error"].notna()]
    wide = scored.pivot_table(
        index=["nowcast_date", "target_quarter"], columns="label", values="error"
    )
    return wide.dropna(how="any").sort_index()


def advantage_concentration(
    errors: pd.DataFrame, benchmark: str = "dfm", top: int = 3
) -> pd.DataFrame:
    if benchmark not in errors:
        return pd.DataFrame()
    quarters = errors.index.get_level_values("target_quarter")
    rows = []
    for model in errors.columns:
        if model == benchmark:
            continue
        d = (errors[model] ** 2 - errors[benchmark] ** 2).groupby(quarters).mean()
        best = d.sort_values(ascending=False).head(top)
        total = float(d.sum())
        rows.append(
            {
                "model": model,
                "benchmark": benchmark,
                "n_quarters": len(d),
                "total_advantage": total,
                f"top{top}_share": float(best.sum() / total) if total else np.nan,
                f"top{top}_quarters": ", ".join(
                    (str(pd.Timestamp(q).to_period("Q")) for q in best.index)
                ),
                "share_quarters_benchmark_wins": float((d > 0).mean()),
            }
        )
    return pd.DataFrame(rows)


def loss_matrix(
    preds: pd.DataFrame,
    target: pd.Series,
    loss: str = "squared",
    block: str | None = None,
    calendar: pd.DataFrame | None = None,
) -> pd.DataFrame:
    errors = error_matrix(preds, target, block=block, calendar=calendar)
    return errors**2 if loss == "squared" else errors.abs()


def efficiency_table(
    manifests: list[dict], preds: pd.DataFrame | None = None
) -> pd.DataFrame:
    rows = []
    for manifest in manifests:
        run_id = manifest.get("run_id", "")
        for model, stats in (manifest.get("compute") or {}).items():
            rows.append(
                {
                    "run_id": run_id,
                    "model": model,
                    "n_calls": stats.get("n_calls", 0),
                    "seconds_total": stats.get("seconds", float("nan")),
                    "peak_rss_mb": stats.get("peak_rss_mb", float("nan")),
                    "finetune_seconds": (stats.get("extra") or {}).get(
                        "finetune_seconds", 0.0
                    ),
                }
            )
    table = pd.DataFrame(rows)
    if table.empty:
        return table
    if preds is not None and "run_id" in preds:
        live = set(preds["run_id"].dropna().unique())
        table = table[table["run_id"].isin(live) & (table["n_calls"] > 0)]
        table = (
            table.groupby("model")
            .agg(
                runs=("run_id", "nunique"),
                n_calls=("n_calls", "sum"),
                seconds_total=("seconds_total", "sum"),
                peak_rss_mb=("peak_rss_mb", "max"),
                finetune_seconds=("finetune_seconds", "sum"),
            )
            .reset_index()
        )
    table["seconds_per_call"] = table["seconds_total"] / table["n_calls"].where(
        table["n_calls"] > 0
    )
    return table.reset_index(drop=True)


def nyfed_comparison(
    preds: pd.DataFrame,
    calendar: pd.DataFrame | None = None,
    nyfed: pd.DataFrame | None = None,
    target: pd.Series | None = None,
    tolerance_days: int = 7,
) -> pd.DataFrame:
    dfm = preds[(preds["model"] == "dfm") & (preds["variant"].fillna("") == "")]
    columns = ["nowcast_date", "target_quarter", "dfm_nowcast"]
    if dfm.empty:
        return pd.DataFrame(columns=columns)
    out = dfm[["nowcast_date", "target_quarter", "yhat"]].rename(
        columns={"yhat": "dfm_nowcast"}
    )
    out["nowcast_date"] = pd.to_datetime(out["nowcast_date"])
    out["target_quarter"] = pd.to_datetime(out["target_quarter"])
    if calendar is not None and (not calendar.empty):
        scored = attach_errors(dfm, pd.Series(dtype=float), calendar=calendar)
        out["weeks_to_release"] = scored["weeks_to_release"].to_numpy()
    if nyfed is None or nyfed.empty:
        out["nyfed_nowcast"] = np.nan
        out["source"] = np.nan
        out["note"] = (
            "NY Fed Staff Nowcast not loaded — run `make data-nyfed` to fetch the official workbooks (see data/raw/nyfed/README.md)"
        )
        return out.sort_values("nowcast_date").reset_index(drop=True)
    external = nyfed.rename(
        columns={"date": "nowcast_date", "nowcast": "nyfed_nowcast"}
    )
    external = external.copy()
    external["nowcast_date"] = pd.to_datetime(external["nowcast_date"])
    external["target_quarter"] = pd.to_datetime(external["target_quarter"])
    merged = pd.merge_asof(
        out.sort_values("nowcast_date"),
        external.sort_values("nowcast_date"),
        on="nowcast_date",
        by="target_quarter",
        direction="backward",
        tolerance=pd.Timedelta(days=tolerance_days),
    )
    if target is not None:
        merged["actual"] = merged["target_quarter"].map(target)
    return merged.sort_values(["target_quarter", "nowcast_date"]).reset_index(drop=True)


def nyfed_summary(comparison: pd.DataFrame, threshold: float = 0.8) -> pd.DataFrame:
    if "source" not in comparison or comparison["nyfed_nowcast"].isna().all():
        return pd.DataFrame()
    rows = []
    for source, group in comparison.dropna(subset=["nyfed_nowcast"]).groupby("source"):
        row = {
            "source": source,
            "n": len(group),
            "quarters": int(group["target_quarter"].nunique()),
            "rho": float(group["dfm_nowcast"].corr(group["nyfed_nowcast"])),
            "is_m1_test": source == "realtime_v1",
        }
        if "actual" in group and group["actual"].notna().any():
            scored = group.dropna(subset=["actual"])
            row["rmse_dfm"] = rmse(scored["dfm_nowcast"] - scored["actual"])
            row["rmse_nyfed"] = rmse(scored["nyfed_nowcast"] - scored["actual"])
        rows.append(row)
    table = pd.DataFrame(rows)
    table["meets_threshold"] = table["rho"] >= threshold
    return table.sort_values("is_m1_test", ascending=False).reset_index(drop=True)


def ablation_table(
    preds: pd.DataFrame,
    target: pd.Series,
    suffix: str,
    calendar: pd.DataFrame | None = None,
) -> pd.DataFrame:
    scored = attach_errors(preds, target, calendar=calendar)
    scored["label"] = _model_label(scored)
    scored = scored[scored["error"].notna()]
    by_label = dict(scored.groupby("label").__iter__())
    rows = []
    for label, ablated in by_label.items():
        name, _, variant = label.partition(":")
        if not name.endswith(suffix):
            continue
        twin = name[: -len(suffix)] + (f":{variant}" if variant else "")
        if twin not in by_label:
            continue
        real = by_label[twin]
        dates = set(ablated["nowcast_date"]) & set(real["nowcast_date"])
        if not dates:
            continue
        a = ablated[ablated["nowcast_date"].isin(dates)]["error"]
        r = real[real["nowcast_date"].isin(dates)]["error"]
        rmse_real, rmse_ablated = (rmse(r), rmse(a))
        rows.append(
            {
                "model": twin,
                "n": len(dates),
                "rmse_real_time": rmse_real,
                "rmse_balanced_panel": rmse_ablated,
                "rmse_gain_pct": 100 * (rmse_real - rmse_ablated) / rmse_real,
            }
        )
    return pd.DataFrame(rows).sort_values("rmse_gain_pct", ascending=False)


def ablation_decomposition(
    preds: pd.DataFrame,
    target: pd.Series,
    calendar: pd.DataFrame | None = None,
    revisions_suffix: str = "_final_vintage",
    balanced_suffix: str = "_balanced_panel",
    episodes: dict[str, tuple[str, str]] | None = None,
) -> pd.DataFrame:
    if episodes:
        scored_all = attach_errors(preds, target, calendar=calendar, episodes=episodes)
        frames = []
        for name in ["full", *sorted(set(scored_all["episode"]))]:
            subset = (
                preds
                if name == "full"
                else preds.loc[scored_all.index[scored_all["episode"] == name]]
            )
            part = ablation_decomposition(
                subset,
                target,
                calendar=calendar,
                revisions_suffix=revisions_suffix,
                balanced_suffix=balanced_suffix,
            )
            if not part.empty:
                frames.append(part.assign(episode=name))
        if not frames:
            return pd.DataFrame()
        out = pd.concat(frames, ignore_index=True)
        return out[["episode", *[c for c in out.columns if c != "episode"]]]
    scored = attach_errors(preds, target, calendar=calendar)
    scored["label"] = _model_label(scored)
    scored = scored[scored["error"].notna()]
    by_label = dict(scored.groupby("label").__iter__())
    rows = []
    for label, real in by_label.items():
        name, _, variant = label.partition(":")
        if name.endswith((revisions_suffix, balanced_suffix)):
            continue
        tail = f":{variant}" if variant else ""
        revised_label = f"{name}{revisions_suffix}{tail}"
        balanced_label = f"{name}{balanced_suffix}{tail}"
        if revised_label not in by_label or balanced_label not in by_label:
            continue
        revised, balanced = (by_label[revised_label], by_label[balanced_label])
        key = ["nowcast_date", "target_quarter"]
        dates = (
            set(map(tuple, real[key].to_numpy()))
            & set(map(tuple, revised[key].to_numpy()))
            & set(map(tuple, balanced[key].to_numpy()))
        )
        if not dates:
            continue

        def _errors(frame, _dates=dates, _key=key):
            mask = [tuple(row) in _dates for row in frame[_key].to_numpy()]
            return frame.loc[mask, "error"]

        r, v, b = (rmse(_errors(real)), rmse(_errors(revised)), rmse(_errors(balanced)))
        rows.append(
            {
                "model": label,
                "n": len(dates),
                "rmse_real_time": r,
                "rmse_final_vintage": v,
                "rmse_balanced_panel": b,
                "revisions_pct": 100 * (r - v) / r,
                "ragged_edge_pct": 100 * (v - b) / r,
                "total_pct": 100 * (r - b) / r,
            }
        )
    return pd.DataFrame(rows).sort_values("ragged_edge_pct", ascending=False)


def seed_sensitivity(
    preds: pd.DataFrame,
    target: pd.Series,
    calendar: pd.DataFrame | None = None,
    seed_prefix: str = "seed",
) -> pd.DataFrame:
    scored = attach_errors(preds, target, calendar=calendar)
    scored = scored[scored["error"].notna()]
    scored["variant"] = scored["variant"].fillna("")
    base_models = set(
        scored.loc[scored["variant"].str.startswith(seed_prefix), "model"]
    )
    scored = scored[scored["model"].isin(base_models)].copy()
    if scored.empty:
        return pd.DataFrame()
    seeded = scored["variant"].str.startswith(seed_prefix)
    scored["seed_label"] = np.where(seeded, scored["variant"], "base")
    per_seed = (
        scored.groupby(["model", "seed_label"])["error"]
        .apply(rmse)
        .rename("rmse")
        .reset_index()
    )
    out = (
        per_seed.groupby("model")["rmse"]
        .agg(
            n_seeds="count",
            rmse_mean="mean",
            rmse_sd="std",
            rmse_min="min",
            rmse_max="max",
        )
        .reset_index()
    )
    out["rmse_range_pct"] = 100 * (out["rmse_max"] - out["rmse_min"]) / out["rmse_mean"]
    return out.sort_values("rmse_mean")
