from __future__ import annotations
import numpy as np
import pandas as pd
from scipy import stats
from src.eval.metrics import CYCLE_BLOCKS, _model_label, attach_errors, error_matrix


def _newey_west_variance(d: np.ndarray, lags: int) -> float:
    n = len(d)
    centred = d - d.mean()
    gamma0 = float(centred @ centred) / n
    total = gamma0
    for lag in range(1, lags + 1):
        if lag >= n:
            break
        cov = float(centred[lag:] @ centred[:-lag]) / n
        weight = 1.0 - lag / (lags + 1.0)
        total += 2.0 * weight * cov
    return total


def dm_test(
    e1: pd.Series,
    e2: pd.Series,
    h: int = 1,
    loss: str = "squared",
    hac_lags: int | None = None,
    harvey_correction: bool = True,
    clusters=None,
) -> tuple[float, float]:
    a = np.asarray(e1, dtype=float)
    b = np.asarray(e2, dtype=float)
    if a.shape != b.shape:
        raise ValueError("Error series must be aligned and of equal length")
    keep = np.isfinite(a) & np.isfinite(b)
    a, b = (a[keep], b[keep])
    if loss == "squared":
        d = a**2 - b**2
    elif loss == "absolute":
        d = np.abs(a) - np.abs(b)
    else:
        raise ValueError(f"Unknown loss: {loss!r}")
    if clusters is not None:
        labels = np.asarray(clusters)[keep]
        d = pd.Series(d).groupby(labels, sort=True).mean().to_numpy()
    n = len(d)
    if n < 8:
        return (float("nan"), float("nan"))
    lags = hac_lags if hac_lags is not None else max(h - 1, 0)
    variance = _newey_west_variance(d, lags)
    if not np.isfinite(variance) or variance <= 0:
        return (float("nan"), float("nan"))
    stat = d.mean() / np.sqrt(variance / n)
    if harvey_correction:
        factor = (n + 1 - 2 * h + h * (h - 1) / n) / n
        stat *= np.sqrt(max(factor, 1e-12))
    pvalue = 2 * (1 - stats.t.cdf(abs(stat), df=n - 1))
    return (float(stat), float(pvalue))


def dm_table(
    preds: pd.DataFrame,
    target: pd.Series,
    benchmark: str = "dfm",
    calendar: pd.DataFrame | None = None,
    hac_lags: int | None = 4,
    loss: str = "squared",
    cluster: str | None = "target_quarter",
) -> pd.DataFrame:
    rows = []
    for block in [None, *CYCLE_BLOCKS]:
        errors = error_matrix(preds, target, block=block, calendar=calendar)
        if benchmark not in errors.columns or errors.empty:
            continue
        labels = errors.index.get_level_values(cluster) if cluster else None
        n_clusters = len(set(labels)) if cluster else len(errors)
        for model in errors.columns:
            if model == benchmark:
                continue
            stat, pvalue = dm_test(
                errors[model],
                errors[benchmark],
                h=1,
                loss=loss,
                hac_lags=hac_lags,
                clusters=labels,
            )
            rows.append(
                {
                    "block": block or "all",
                    "model": model,
                    "benchmark": benchmark,
                    "n": len(errors),
                    "n_clusters": n_clusters,
                    "dm_stat": stat,
                    "p_value": pvalue,
                    "better_than_benchmark": bool(np.isfinite(stat) and stat < 0),
                }
            )
    return pd.DataFrame(rows)


def holm(pvalues) -> np.ndarray:
    p = np.asarray(pvalues, dtype=float)
    adjusted = np.full(len(p), np.nan)
    valid = np.flatnonzero(np.isfinite(p))
    m = len(valid)
    running = 0.0
    for rank, idx in enumerate(valid[np.argsort(p[valid], kind="stable")]):
        running = max(running, min(1.0, (m - rank) * p[idx]))
        adjusted[idx] = running
    return adjusted


def prespecified_tests(
    preds: pd.DataFrame,
    target: pd.Series,
    families: dict[str, dict],
    calendar: pd.DataFrame | None = None,
    episodes: dict | None = None,
    hac_lags: int | None = 4,
    alpha: float = 0.1,
) -> pd.DataFrame:
    scored = attach_errors(preds, target, calendar=calendar, episodes=episodes)
    scored["label"] = _model_label(scored)
    scored = scored[scored["error"].notna()]
    rows = []
    for family, spec in families.items():
        block = spec.get("block", "all")
        family_rows = []
        for episode in spec.get("episodes", ["full"]):
            cell = scored if episode == "full" else scored[scored["episode"] == episode]
            if block != "all":
                cell = cell[cell["block"] == block]
            wide = cell.pivot_table(
                index=["nowcast_date", "target_quarter"],
                columns="label",
                values="error",
            )
            for model in spec["models"]:
                for other in spec["against"]:
                    if model not in wide or other not in wide:
                        continue
                    pair = wide[[model, other]].dropna()
                    quarters = pair.index.get_level_values("target_quarter")
                    stat, pvalue = dm_test(
                        pair[model], pair[other], hac_lags=hac_lags, clusters=quarters
                    )
                    family_rows.append(
                        {
                            "family": family,
                            "episode": episode,
                            "block": block,
                            "model": model,
                            "against": other,
                            "n": len(pair),
                            "n_quarters": len(set(quarters)),
                            "rmse_model": float(np.sqrt((pair[model] ** 2).mean())),
                            "rmse_against": float(np.sqrt((pair[other] ** 2).mean())),
                            "dm_stat": stat,
                            "p_value": pvalue,
                        }
                    )
        if not family_rows:
            continue
        frame = pd.DataFrame(family_rows)
        frame["p_holm"] = holm(frame["p_value"])
        frame["finding"] = np.where(
            frame["p_holm"] < alpha,
            np.where(frame["dm_stat"] < 0, "model better", "model worse"),
            "not significant",
        )
        rows.append(frame)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
