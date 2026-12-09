from __future__ import annotations
import numpy as np
import pandas as pd
from scipy import stats
from src.eval.dm_test import _newey_west_variance, holm
from src.eval.metrics import _model_label, attach_errors


def country_errors(
    preds: pd.DataFrame, target: pd.Series, calendar=None, episodes=None
) -> pd.DataFrame:
    scored = attach_errors(preds, target, calendar=calendar, episodes=episodes)
    scored["label"] = _model_label(scored)
    scored = scored[np.isfinite(scored["error"])]
    return scored[["label", "nowcast_date", "target_quarter", "error", "episode"]]


def pooled_dm(
    errors: dict[str, pd.DataFrame],
    model: str,
    against: str,
    scale: dict[str, float],
    episode: str = "full",
    hac_lags: int = 4,
    loss: str = "squared",
) -> dict:
    power = 2 if loss == "squared" else 1
    per_quarter, mse_a, mse_b, n_rows = ([], [], [], 0)
    for country, frame in errors.items():
        if country not in scale or not np.isfinite(scale[country]):
            continue
        cell = frame if episode == "full" else frame[frame["episode"] == episode]
        wide = cell.pivot_table(
            index=["nowcast_date", "target_quarter"], columns="label", values="error"
        )
        if model not in wide or against not in wide:
            continue
        pair = wide[[model, against]].dropna()
        if pair.empty:
            continue
        a2 = pair[model].abs() ** power / scale[country]
        b2 = pair[against].abs() ** power / scale[country]
        quarters = pair.index.get_level_values("target_quarter")
        per_quarter.append((a2 - b2).groupby(quarters).mean().rename(country))
        mse_a.append(float(a2.mean()))
        mse_b.append(float(b2.mean()))
        n_rows += len(pair)
    if not per_quarter:
        return {"n_countries": 0}
    d = pd.concat(per_quarter, axis=1).mean(axis=1).sort_index().to_numpy()
    n = len(d)
    variance = _newey_west_variance(d, hac_lags) if n >= 8 else np.nan
    stat = d.mean() / np.sqrt(variance / n) if variance and variance > 0 else np.nan
    stat = stat * np.sqrt((n - 1) / n) if np.isfinite(stat) else stat
    p = 2 * (1 - stats.t.cdf(abs(stat), df=n - 1)) if np.isfinite(stat) else np.nan
    return {
        "n_countries": len(per_quarter),
        "n_quarters": n,
        "n": n_rows,
        "rel_mse_model": float(np.mean(mse_a)),
        "rel_mse_against": float(np.mean(mse_b)),
        "dm_stat": float(stat),
        "p_value": float(p),
    }


def pooled_family(
    errors: dict[str, pd.DataFrame],
    family: str,
    spec: dict,
    scale: dict[str, float],
    hac_lags: int = 4,
    alpha: float = 0.1,
    loss: str = "squared",
) -> pd.DataFrame:
    rows = []
    for episode in spec.get("episodes", ["full"]):
        for model in spec["models"]:
            for against in spec["against"]:
                result = pooled_dm(
                    errors, model, against, scale, episode, hac_lags, loss=loss
                )
                if result.get("n_countries"):
                    rows.append(
                        {
                            "family": family,
                            "episode": episode,
                            "model": model,
                            "against": against,
                            **result,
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


def country_sign_test(
    errors: dict[str, pd.DataFrame], model: str, against: str, episode: str = "full"
) -> dict:
    wins = losses = 0
    for frame in errors.values():
        cell = frame if episode == "full" else frame[frame["episode"] == episode]
        wide = cell.pivot_table(
            index=["nowcast_date", "target_quarter"], columns="label", values="error"
        )
        if model not in wide or against not in wide:
            continue
        pair = wide[[model, against]].dropna()
        if pair.empty:
            continue
        a, b = (float((pair[model] ** 2).mean()), float((pair[against] ** 2).mean()))
        wins += a < b
        losses += a > b
    n = wins + losses
    p = stats.binomtest(wins, n, 0.5).pvalue if n else np.nan
    return {"countries_model_better": wins, "countries": n, "sign_p": float(p)}
