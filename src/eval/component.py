from __future__ import annotations
import numpy as np
import pandas as pd
from src.data.transforms import transform_panel


def first_releases(matrix: pd.DataFrame, series_id: str, spec: dict) -> pd.Series:
    matrix = matrix.sort_index(axis=1)
    published = matrix.notna()
    seen = published.any(axis=1)
    first = published[seen].idxmax(axis=1)
    values = {}
    for vintage, months in first.groupby(first).groups.items():
        raw = matrix[[vintage]].rename(columns={vintage: series_id})
        transformed = transform_panel(raw, spec)
        if series_id not in transformed:
            continue
        column = transformed[series_id]
        for month in months:
            values[month] = column.get(month, np.nan)
    return pd.Series(values, dtype=float).sort_index()


def ar_forecast(history, horizon: int, max_lags: int = 12, min_obs: int = 36):
    y = np.asarray(history, dtype=float)
    y = y[np.isfinite(y)]
    if len(y) < max(min_obs, max_lags + 12) or horizon < 1:
        return np.full(max(horizon, 0), np.nan)
    target = y[max_lags:]
    n = len(target)
    lags = np.column_stack(
        [y[max_lags - k : len(y) - k] for k in range(1, max_lags + 1)]
    )
    best = None
    for p in range(1, max_lags + 1):
        design = np.column_stack([np.ones(n), lags[:, :p]])
        beta, *_ = np.linalg.lstsq(design, target, rcond=None)
        resid = target - design @ beta
        bic = n * np.log(max(float(resid @ resid) / n, 1e-12)) + (p + 1) * np.log(n)
        if best is None or bic < best[0]:
            best = (bic, p, beta)
    _, p, beta = best
    path = list(y[-p:])
    out = []
    for _ in range(horizon):
        value = float(beta[0] + np.dot(beta[1:], path[::-1][:p]))
        out.append(value)
        path.append(value)
    return np.asarray(out)


def ragged_tasks(monthly_panel: pd.DataFrame, target_quarter) -> list[dict]:
    months = pd.date_range(pd.Timestamp(target_quarter), periods=3, freq="MS")
    tasks = []
    for column in monthly_panel.columns:
        series = monthly_panel[column]
        last_known = series.last_valid_index()
        if last_known is None or last_known >= months[-1]:
            continue
        block = series.reindex(months)
        if not block.isna().any():
            continue
        horizon = (months[-1].year - last_known.year) * 12 + (
            months[-1].month - last_known.month
        )
        path = pd.date_range(
            last_known + pd.DateOffset(months=1), periods=horizon, freq="MS"
        )
        evaluated = [
            (step + 1, month)
            for step, month in enumerate(path)
            if month in months and pd.isna(block.get(month))
        ]
        if evaluated:
            tasks.append(
                {
                    "series": column,
                    "history": series.dropna().to_numpy(dtype=float),
                    "horizon": horizon,
                    "evaluated": evaluated,
                }
            )
    return tasks


def forecast_rows(tasks: list[dict], model: str, paths: np.ndarray) -> list[dict]:
    rows = []
    for task, path in zip(tasks, paths):
        for step, month in task["evaluated"]:
            value = float(path[step - 1]) if step - 1 < len(path) else np.nan
            rows.append(
                {
                    "series": task["series"],
                    "month": month,
                    "step": step,
                    "model": model,
                    "forecast": value,
                }
            )
    return rows


def component_errors(forecasts: pd.DataFrame, outturns: dict) -> pd.DataFrame:
    truth = pd.concat(
        {sid: values for sid, values in outturns.items()}, names=["series", "month"]
    ).rename("truth")
    scored = forecasts.join(truth, on=["series", "month"])
    scored["error"] = scored["forecast"] - scored["truth"]
    return scored[np.isfinite(scored["error"])].reset_index(drop=True)


def component_ratios(scored: pd.DataFrame, benchmark: str = "ar") -> pd.DataFrame:
    key = ["nowcast_date", "target_quarter", "series", "month"]
    wide = scored.pivot_table(index=key, columns="model", values="error")
    rows = []
    for model in [m for m in wide.columns if m != benchmark]:
        pair = wide[[model, benchmark]].dropna()
        for series, group in pair.groupby(level="series"):
            rows.append(
                {
                    "model": model,
                    "series": series,
                    "n": len(group),
                    "mse_ratio": float(
                        (group[model] ** 2).mean() / (group[benchmark] ** 2).mean()
                    ),
                }
            )
    return pd.DataFrame(rows)


def component_tests(
    scored: pd.DataFrame, benchmark: str = "ar", hac_lags: int = 4, alpha: float = 0.1
) -> pd.DataFrame:
    from scipy import stats
    from src.eval.dm_test import _newey_west_variance, holm

    key = ["nowcast_date", "target_quarter", "series", "month"]
    wide = scored.pivot_table(index=key, columns="model", values="error")
    rows = []
    for model in [m for m in wide.columns if m != benchmark]:
        pair = wide[[model, benchmark]].dropna()
        series = pair.index.get_level_values("series")
        scale = (pair[benchmark] ** 2).groupby(series).mean()
        scale = scale.reindex(series).to_numpy()
        d = (pair[model] ** 2 - pair[benchmark] ** 2).to_numpy() / scale
        quarters = pair.index.get_level_values("target_quarter")
        dq = pd.Series(d).groupby(np.asarray(quarters), sort=True).mean().to_numpy()
        n = len(dq)
        variance = _newey_west_variance(dq, hac_lags)
        stat = dq.mean() / np.sqrt(variance / n) if variance > 0 else np.nan
        stat *= np.sqrt((n - 1) / n)
        p = 2 * (1 - stats.t.cdf(abs(stat), df=n - 1)) if np.isfinite(stat) else np.nan
        ratio = float((pair[model] ** 2 / scale).mean())
        rows.append(
            {
                "model": model,
                "against": benchmark,
                "n": len(pair),
                "n_quarters": n,
                "n_series": int(pd.Series(series).nunique()),
                "relative_mse": ratio,
                "dm_stat": float(stat),
                "p_value": float(p),
            }
        )
    table = pd.DataFrame(rows)
    if table.empty:
        return table
    table["p_holm"] = holm(table["p_value"])
    table["finding"] = np.where(
        table["p_holm"] < alpha,
        np.where(table["dm_stat"] < 0, "model better", "model worse"),
        "not significant",
    )
    return table
