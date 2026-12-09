from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from scipy import stats
from src.eval import metrics
from src.eval.dm_test import _newey_west_variance, holm
from src.experiments import phase2, phase2_eval
from src.experiments.run_backtest import _calendar_for, _load_target, load_config

CONFIG = Path("configs/oecd/posthoc.yaml")
CONFIG_DIR = Path("configs/oecd/posthoc")
NAIVE = {"last": "last:masked_blocks", "histmean": "histmean:masked_blocks"}


def settings() -> dict:
    return yaml.safe_load(CONFIG.read_text())


def add_naive_fills(post: dict, cfg: dict, errors: dict) -> dict:
    episodes = phase2_eval._episode_table()
    for window in post["windows"]:
        regime = phase2.regime_name(window)
        for country in phase2.countries(cfg):
            exp = load_config(str(CONFIG_DIR / f"experiment_{country}_{regime}.yaml"))
            data_cfg = load_config(exp["data_config"])
            preds = metrics.load_predictions(Path(exp["output_dir"]))
            target, releases = _load_target(Path(data_cfg["processed_dir"]))
            train_start = pd.Timestamp(
                data_cfg["sample"].get("train_start", "1900-01-01")
            )
            fixed = phase2_eval.apply_failure_rule(
                preds,
                target,
                releases,
                window,
                train_start,
                float(cfg["failure_rule"]["max_multiple"]),
            )
            scored = metrics.attach_errors(
                fixed.drop(columns=["label", "replaced"]),
                target,
                calendar=_calendar_for(exp, data_cfg),
                episodes=episodes,
            )
            scored["label"] = metrics._model_label(scored)
            scored = scored[np.isfinite(scored["error"])]
            keep = ["label", "nowcast_date", "target_quarter", "error", "episode"]
            errors[regime][country] = pd.concat(
                [errors[regime][country], scored[keep]], ignore_index=True
            )
    return errors


def wide_tables(errors: dict) -> dict:
    out: dict = {}
    for regime, pool in errors.items():
        out[regime] = {}
        for country, frame in pool.items():
            table = frame.pivot_table(
                index=["nowcast_date", "target_quarter"],
                columns="label",
                values="error",
            )
            episode = frame.drop_duplicates(["nowcast_date", "target_quarter"])
            episode = episode.set_index(["nowcast_date", "target_quarter"])["episode"]
            out[regime][country] = (table, episode.reindex(table.index))
    return out


def quarter_series(
    pool: dict,
    model: str,
    against: str,
    scale: dict[str, float] | None,
    episode: str = "normal",
    timing: str | None = None,
    skip: str | None = None,
) -> pd.DataFrame:
    a_parts, b_parts = ([], [])
    for country, (table, row_episode) in pool.items():
        if country == skip or model not in table or against not in table:
            continue
        keep = np.ones(len(table), dtype=bool)
        if episode != "full":
            keep &= (row_episode == episode).to_numpy()
        dates = table.index.get_level_values("nowcast_date")
        quarters = table.index.get_level_values("target_quarter")
        if timing is not None:
            ended = dates >= quarters + pd.DateOffset(months=3)
            keep &= ended if timing == "after_quarter_end" else ~ended
        pair = table.loc[keep, [model, against]].dropna()
        if pair.empty:
            continue
        unit = 1.0 if scale is None else scale[country]
        by_quarter = (pair**2 / unit).groupby(level="target_quarter").mean()
        a_parts.append(by_quarter[model].rename(country))
        b_parts.append(by_quarter[against].rename(country))
    if not a_parts:
        return pd.DataFrame(columns=["a", "b"])
    a = pd.concat(a_parts, axis=1).mean(axis=1)
    b = pd.concat(b_parts, axis=1).mean(axis=1)
    return pd.DataFrame({"a": a, "b": b}).sort_index()


def dm_from_series(d: np.ndarray, lags: int) -> tuple[float, float, float]:
    n = len(d)
    variance = _newey_west_variance(d, lags)
    if n < 8 or not np.isfinite(variance) or variance <= 0:
        return (float("nan"), float("nan"), float("nan"))
    se = float(np.sqrt(variance / n))
    stat = d.mean() / se * np.sqrt((n - 1) / n)
    return (float(stat), float(2 * (1 - stats.t.cdf(abs(stat), df=n - 1))), se)


def block_indices(n: int, block: int, reps: int, rng) -> np.ndarray:
    block = max(1, min(block, n))
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(reps, n_blocks))
    index = starts[:, :, None] + np.arange(block)[None, None, :]
    return index.reshape(reps, -1)[:, :n]


def effect(series: pd.DataFrame, post: dict, lags: int, rng) -> dict:
    a, b = (series["a"].to_numpy(), series["b"].to_numpy())
    n = len(a)
    if n < 8:
        return {"n_quarters": n}
    d = a - b
    row = {"n_quarters": n, "ratio": float(a.mean() / b.mean())}
    stat, p, se = dm_from_series(d, lags)
    row.update(dm_stat=stat, p_value=p)
    for other in post["hac_lags_sensitivity"]:
        row[f"p_lag{other}"] = dm_from_series(d, int(other))[1]
    boot = post["bootstrap"]
    index = block_indices(
        n, int(boot["block_quarters"]), int(boot["replications"]), rng
    )
    ratios = a[index].mean(axis=1) / b[index].mean(axis=1)
    for level in post["ci_levels"]:
        tail = (1 - level) / 2
        low, high = np.quantile(ratios, [tail, 1 - tail])
        tag = round(level * 100)
        row[f"ci{tag}_low"], row[f"ci{tag}_high"] = (float(low), float(high))
    centred = d[index].mean(axis=1) - d.mean()
    row["p_bootstrap"] = float((np.abs(centred) >= abs(d.mean())).mean())
    alpha, power = (float(post["power"]["alpha"]), float(post["power"]["power"]))
    critical = stats.t.ppf(1 - alpha / 2, n - 1) + stats.t.ppf(power, n - 1)
    row["mde_pct_of_comparator"] = float(100 * critical * se / b.mean())
    row["equivalence_margin_pct"] = float(
        100 * max(row["ci90_high"] - 1, 1 / row["ci90_low"] - 1)
    )
    return row


def registered_pairs(cfg: dict, errors: dict) -> list[dict]:
    pairs = []
    for family, spec in cfg["families"].items():
        regime = phase2.regime_name(spec["window"])
        labels = set().union(*[set(f["label"]) for f in errors[regime].values()])
        for model in phase2_eval._resolve(cfg, spec["models"], labels):
            for against in phase2_eval._resolve(cfg, spec["against"], labels):
                pairs.append(
                    {
                        "family": family,
                        "regime": regime,
                        "model": model,
                        "against": against,
                    }
                )
    return pairs


def naive_pairs(cfg: dict, post: dict) -> list[dict]:
    pairs = []
    for window in post["windows"]:
        regime = phase2.regime_name(window)
        for fill in post["naive_fills"]:
            label = NAIVE[fill]
            for against in ("bridge", "mean"):
                pairs.append(
                    {
                        "family": "X_naive_fill",
                        "regime": regime,
                        "model": label,
                        "against": against,
                    }
                )
            for model in [cfg["ar_completed"], *cfg["completed"]]:
                pairs.append(
                    {
                        "family": "X_naive_fill",
                        "regime": regime,
                        "model": model,
                        "against": label,
                    }
                )
    return pairs


def effect_table(
    pairs: list[dict],
    wide: dict,
    scale: dict | None,
    post: dict,
    cfg: dict,
    episode: str = "normal",
    timing: str | None = None,
) -> pd.DataFrame:
    rng = np.random.default_rng(int(post["bootstrap"]["seed"]))
    rows = []
    for pair in pairs:
        series = quarter_series(
            wide[pair["regime"]], pair["model"], pair["against"], scale, episode, timing
        )
        rows.append(
            {
                **pair,
                "episode": episode,
                **effect(series, post, int(cfg["hac_lags"]), rng),
            }
        )
    table = pd.DataFrame(rows).dropna(subset=["p_value"])
    table["p_holm"] = table.groupby("family")["p_value"].transform(
        lambda p: holm(p.to_numpy())
    )
    for level in (0.1, 0.05):
        table[f"finding_{int(level * 100)}pct"] = np.where(
            table["p_holm"] < level,
            np.where(table["dm_stat"] < 0, "model better", "model worse"),
            "not significant",
        )
    return table


def leave_one_country_out(
    pairs: list[dict], wide: dict, scale: dict, cfg: dict
) -> pd.DataFrame:
    rows = []
    for pair in pairs:
        pool = wide[pair["regime"]]
        ratios, p_values = ([], [])
        for country in pool:
            series = quarter_series(
                pool, pair["model"], pair["against"], scale, skip=country
            )
            if len(series) < 8:
                continue
            ratios.append(series["a"].mean() / series["b"].mean())
            p_values.append(
                dm_from_series(
                    (series["a"] - series["b"]).to_numpy(), int(cfg["hac_lags"])
                )[1]
            )
        rows.append(
            {
                **pair,
                "ratio_min": float(np.min(ratios)),
                "ratio_max": float(np.max(ratios)),
                "p_min": float(np.min(p_values)),
                "p_max": float(np.max(p_values)),
            }
        )
    return pd.DataFrame(rows)


def mean_scale(wide: dict, regime: str) -> dict[str, float]:
    out = {}
    for country, (table, episode) in wide[regime].items():
        calm = table.loc[(episode == "normal").to_numpy(), "mean"].dropna()
        out[country] = float((calm**2).mean())
    return out


def decomposition(cfg: dict, wide: dict, scale: dict) -> pd.DataFrame:
    models = [
        "bridge",
        "ridge_bridge",
        "pooled_bridge",
        "ar1",
        "dfm",
        cfg["ar_completed"],
        *NAIVE.values(),
        *cfg["completed"],
        *cfg["univariate"],
    ]
    rows = []
    for regime, pool in wide.items():
        for model in models:
            noise, signal, gap, base = ([], [], [], [])
            for country, (table, episode) in pool.items():
                if model not in table or "mean" not in table:
                    continue
                calm = (episode == "normal").to_numpy()
                pair = table.loc[calm, [model, "mean"]].dropna()
                if pair.empty:
                    continue
                dev = pair[model] - pair["mean"]
                unit = scale[country]
                by_quarter = (
                    pd.DataFrame(
                        {
                            "noise": dev**2 / unit,
                            "signal": -2 * dev * pair["mean"] / unit,
                            "gap": (pair[model] ** 2 - pair["mean"] ** 2) / unit,
                            "base": pair["mean"] ** 2 / unit,
                        }
                    )
                    .groupby(level="target_quarter")
                    .mean()
                )
                noise.append(by_quarter["noise"].rename(country))
                signal.append(by_quarter["signal"].rename(country))
                gap.append(by_quarter["gap"].rename(country))
                base.append(by_quarter["base"].rename(country))
            if not noise:
                continue

            def pooled(parts: list[pd.Series]) -> float:
                return float(pd.concat(parts, axis=1).mean(axis=1).mean())

            rows.append(
                {
                    "regime": regime,
                    "model": model,
                    "n_countries": len(noise),
                    "mse_mean": pooled(base),
                    "added_variance": pooled(noise),
                    "captured_signal": pooled(signal),
                    "mse_gap_to_mean": pooled(gap),
                }
            )
    table = pd.DataFrame(rows)
    table["share_of_variance_repaid"] = (
        table["captured_signal"] / table["added_variance"]
    )
    return table


def crisis_country_rmse(cfg: dict) -> pd.DataFrame:
    rmse = pd.read_csv(Path(cfg["output_root"]) / "phase2" / "country_rmse.csv")
    regime = phase2.regime_name(cfg["confirmatory_window"])
    cell = rmse[rmse["regime"].isin([regime, "expanding"])]
    wide = cell.pivot_table(
        index=["regime", "episode", "country"], columns="model", values="rmse"
    )
    rows = []
    for (reg, episode), block in wide.groupby(level=["regime", "episode"]):
        for model in block.columns:
            for against in ("mean", "dfm"):
                if model == against or against not in block:
                    continue
                ratio = (block[model] / block[against]).dropna()
                if ratio.empty:
                    continue
                rows.append(
                    {
                        "regime": reg,
                        "episode": episode,
                        "model": model,
                        "against": against,
                        "median_ratio": float(ratio.median()),
                        "countries_below_one": int((ratio < 1).sum()),
                        "countries": len(ratio),
                    }
                )
    return pd.DataFrame(rows)


def sample_by_country(wide: dict, regime: str = "expanding") -> pd.DataFrame:
    rows = []
    for country, (table, episode) in wide[regime].items():
        scored = table["mean"].dropna()
        quarters = scored.index.get_level_values("target_quarter")
        calm = (episode.reindex(scored.index) == "normal").to_numpy()
        rows.append(
            {
                "country": country,
                "first_quarter": str(pd.Period(quarters.min(), "Q")),
                "last_quarter": str(pd.Period(quarters.max(), "Q")),
                "target_quarters": int(quarters.nunique()),
                "calm_quarters": int(quarters[calm].nunique()),
                "nowcasts": len(scored),
            }
        )
    return pd.DataFrame(rows)


def dose_bootstrap(cfg: dict, post: dict, errors: dict) -> pd.DataFrame:
    spec = cfg["dose_response"]
    regimes = [phase2.regime_name(w) for w in cfg["windows"]]
    models = sorted(
        {*spec["comparators"], *[m for s in spec["strategies"] for m in cfg[s]]}
    )
    countries = sorted(errors[regimes[0]])
    quarters = sorted(
        {q for r in regimes for f in errors[r].values() for q in f["target_quarter"]}
    )
    position = {q: i for i, q in enumerate(quarters)}
    shape = (len(regimes), len(countries), len(models), len(quarters))
    sse, count = (np.zeros(shape), np.zeros(shape))
    for i, regime in enumerate(regimes):
        for j, country in enumerate(countries):
            frame = errors[regime][country]
            calm = frame[
                (frame["episode"] == spec["episode"]) & frame["label"].isin(models)
            ]
            grouped = (
                calm.assign(sq=calm["error"] ** 2)
                .groupby(["label", "target_quarter"])["sq"]
                .agg(["sum", "size"])
            )
            for (label, quarter), row in grouped.iterrows():
                k, q = (models.index(label), position[quarter])
                sse[i, j, k, q], count[i, j, k, q] = (row["sum"], row["size"])
    rank = np.arange(1, len(regimes) + 1, dtype=float)
    weight = (rank - rank.mean()) / ((rank - rank.mean()) ** 2).sum()

    def median_slopes(index: np.ndarray) -> dict:
        rmse = np.sqrt(sse[..., index].sum(-1) / count[..., index].sum(-1))
        out = {}
        for comparator in spec["comparators"]:
            base = rmse[:, :, models.index(comparator)]
            for strategy in spec["strategies"]:
                columns = [models.index(m) for m in cfg[strategy]]
                ratio = np.median(rmse[:, :, columns] / base[:, :, None], axis=2)
                slopes = np.tensordot(weight, np.log(ratio), axes=(0, 0))
                out[comparator, strategy] = (
                    float(np.median(slopes)),
                    int((slopes > 0).sum()),
                )
        return out

    n = len(quarters)
    used = np.flatnonzero(count.sum(axis=(0, 1, 2)) > 0)
    point = median_slopes(used)
    boot = post["bootstrap"]
    rng = np.random.default_rng(int(boot["seed"]))
    reps = int(boot["replications"])
    draws = block_indices(len(used), int(boot["block_quarters"]), reps, rng)
    samples = {key: np.empty(reps) for key in point}
    for r in range(reps):
        for key, (value, _) in median_slopes(used[draws[r]]).items():
            samples[key][r] = value
    rows = []
    for (comparator, strategy), (value, positive) in point.items():
        s = samples[comparator, strategy]
        rows.append(
            {
                "comparator": comparator,
                "strategy": strategy,
                "n_quarters": len(used),
                "all_quarters": n,
                "median_slope": value,
                "countries_positive": positive,
                "ci90_low": float(np.quantile(s, 0.05)),
                "ci90_high": float(np.quantile(s, 0.95)),
                "share_nonpositive": float((s <= 0).mean()),
            }
        )
    return pd.DataFrame(rows)


def calendar_audit(cfg: dict) -> pd.DataFrame:
    from src.data import oecd_panel

    rows = []
    for country in phase2.countries(cfg):
        data_cfg = load_config(f"configs/oecd/data_{country}.yaml")
        target = pd.read_csv(
            Path(data_cfg["processed_dir"]) / "target_second_release.csv",
            parse_dates=["obs_date", "first_release", "second_release_vintage"],
        ).set_index("obs_date")
        gdp = oecd_panel.gdp_matrix(country)
        first_seen = gdp.notna().idxmax(axis=1).where(gdp.notna().any(axis=1))
        lag = (
            target["second_release_vintage"].dt.to_period("M")
            - target["first_release"].dt.to_period("M")
        ).apply(lambda d: d.n)
        for window in cfg["windows"]:
            regime = phase2.regime_name(window)
            exp = load_config(str(phase2.config_path(country, window)))
            preds = metrics.load_predictions(Path(exp["output_dir"]))
            pairs = preds[["nowcast_date", "target_quarter"]].drop_duplicates()
            released = pairs["target_quarter"].map(target["first_release"])
            seen = pairs["target_quarter"].map(first_seen)
            scored = target.index.isin(pairs["target_quarter"])
            rows.append(
                {
                    "country": country,
                    "regime": regime,
                    "nowcasts": len(pairs),
                    "on_or_after_first_release": int(
                        (pairs["nowcast_date"] >= released).sum()
                    ),
                    "target_gdp_already_in_an_edition": int(
                        (pairs["nowcast_date"] >= seen).sum()
                    ),
                    "quarters": int(scored.sum()),
                    "outturn_one_edition_after_first": int((lag[scored] == 1).sum()),
                }
            )
    return pd.DataFrame(rows)


def run() -> str:
    post, cfg = (settings(), phase2.settings())
    out = Path(post["output_root"])
    out.mkdir(parents=True, exist_ok=True)
    errors, _ = phase2_eval.load_errors(cfg)
    calendar_audit(cfg).to_csv(out / "calendar_audit.csv", index=False)
    pairs = registered_pairs(cfg, errors)
    dose_bootstrap(cfg, post, errors).to_csv(out / "dose_bootstrap.csv", index=False)
    errors = add_naive_fills(post, cfg, errors)
    scale = phase2_eval.dfm_scale(cfg)
    wide = wide_tables(errors)
    extra = naive_pairs(cfg, post)
    calm = effect_table(pairs + extra, wide, scale, post, cfg)
    calm.to_csv(out / "effect_sizes.csv", index=False)
    effect_table(pairs + extra, wide, scale, post, cfg, episode="full").to_csv(
        out / "full_sample.csv", index=False
    )
    timing = [
        effect_table(pairs, wide, scale, post, cfg, timing=when).assign(timing=when)
        for when in ("within_quarter", "after_quarter_end")
    ]
    pd.concat(timing, ignore_index=True).to_csv(out / "timing.csv", index=False)
    weights = [effect_table(pairs, wide, None, post, cfg).assign(weighting="unscaled")]
    by_mean = []
    for regime in {p["regime"] for p in pairs}:
        subset = [p for p in pairs if p["regime"] == regime]
        by_mean.append(effect_table(subset, wide, mean_scale(wide, regime), post, cfg))
    weights.append(pd.concat(by_mean, ignore_index=True).assign(weighting="mean_mse"))
    pd.concat(weights, ignore_index=True).to_csv(out / "weighting.csv", index=False)
    leave_one_country_out(pairs, wide, scale, cfg).to_csv(
        out / "leave_one_country_out.csv", index=False
    )
    decomposition(cfg, wide, scale).to_csv(out / "decomposition.csv", index=False)
    crisis_country_rmse(cfg).to_csv(out / "country_rmse_by_episode.csv", index=False)
    sample_by_country(wide).to_csv(out / "sample_by_country.csv", index=False)
    return str(out)


if __name__ == "__main__":
    print(run())
