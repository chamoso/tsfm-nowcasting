from __future__ import annotations
import numpy as np
import pandas as pd
from src.eval.metrics import attach_errors, comparison_set
from src.eval.recursive import PastErrors, error_frame

LEVELS = (0.1, 0.5, 0.9)
MIN_ERRORS = 8


def pinball(y: np.ndarray, q: np.ndarray, tau: float) -> np.ndarray:
    diff = y - q
    return np.maximum(tau * diff, (tau - 1) * diff)


def empirical_quantiles(
    preds: pd.DataFrame,
    target: pd.Series,
    release_dates: pd.Series,
    calendar: pd.DataFrame,
    min_errors: int = MIN_ERRORS,
) -> pd.DataFrame:
    errors = error_frame(preds, target, release_dates, calendar=calendar)
    scored = attach_errors(preds, target, calendar=calendar)
    variant = scored["variant"].fillna("")
    scored["label"] = np.where(
        variant == "", scored["model"], scored["model"] + ":" + variant
    )
    rows = []
    for label, frame in scored.groupby("label"):
        history = PastErrors(errors[errors["label"] == label], min_obs=min_errors)
        for row in frame.itertuples(index=False):
            past = history.at(row.nowcast_date, horizon=row.weeks_to_release)
            e = past["error"].to_numpy(dtype=float)
            if len(e) >= min_errors:
                offsets = np.quantile(e, LEVELS)
            else:
                offsets = np.full(len(LEVELS), np.nan)
            rows.append(
                {
                    "label": label,
                    "nowcast_date": row.nowcast_date,
                    "target_quarter": row.target_quarter,
                    "y": row.y,
                    "episode": row.episode,
                    **{
                        f"q{int(tau * 100)}": row.yhat + off
                        for tau, off in zip(LEVELS, offsets)
                    },
                }
            )
    return pd.DataFrame(rows)


def native_quantiles(
    preds: pd.DataFrame, target: pd.Series, calendar: pd.DataFrame, episodes=None
) -> pd.DataFrame:
    scored = attach_errors(preds, target, calendar=calendar, episodes=episodes)
    scored = scored.dropna(subset=["yq10", "yq90"])
    if scored.empty:
        return pd.DataFrame()
    variant = scored["variant"].fillna("")
    scored["label"] = np.where(
        variant == "", scored["model"], scored["model"] + ":" + variant
    )
    return scored.rename(columns={"yq10": "q10", "yq50": "q50", "yq90": "q90"})[
        ["label", "nowcast_date", "target_quarter", "y", "episode", "q10", "q50", "q90"]
    ]


def score(quantiles: pd.DataFrame, source: str) -> pd.DataFrame:
    q = quantiles.dropna(subset=["y", "q10", "q50", "q90"])
    if q.empty:
        return pd.DataFrame()
    y = q["y"].to_numpy(dtype=float)
    losses = np.column_stack(
        [pinball(y, q[f"q{int(t * 100)}"].to_numpy(dtype=float), t) for t in LEVELS]
    )
    q = q.assign(
        pinball=losses.mean(axis=1),
        inside=((y >= q["q10"]) & (y <= q["q90"])).astype(float),
        width=(q["q90"] - q["q10"]).astype(float),
    )
    rows = []
    for episode in ["full", *sorted(set(q["episode"]))]:
        cell = q if episode == "full" else q[q["episode"] == episode]
        for label, group in cell.groupby("label"):
            rows.append(
                {
                    "episode": episode,
                    "model": label,
                    "source": source,
                    "n": len(group),
                    "pinball": float(group["pinball"].mean()),
                    "coverage80": float(group["inside"].mean()),
                    "width80": float(group["width"].mean()),
                }
            )
    return pd.DataFrame(rows)


def density_table(
    preds: pd.DataFrame,
    target: pd.Series,
    release_dates: pd.Series,
    calendar: pd.DataFrame,
    episodes: dict | None = None,
) -> pd.DataFrame:
    competitors = comparison_set(preds)
    empirical = empirical_quantiles(competitors, target, release_dates, calendar)
    tagged = attach_errors(competitors, target, calendar=calendar, episodes=episodes)
    episode_of = tagged.set_index(["nowcast_date", "target_quarter"])["episode"]
    episode_of = episode_of[~episode_of.index.duplicated()]
    empirical["episode"] = [
        episode_of.get((d, q), "normal")
        for d, q in zip(empirical["nowcast_date"], empirical["target_quarter"])
    ]
    complete = empirical.dropna(subset=["q10"])
    counts = complete.groupby("nowcast_date")["label"].nunique()
    common = counts[counts == complete["label"].nunique()].index
    empirical = empirical[empirical["nowcast_date"].isin(common)]
    native = native_quantiles(competitors, target, calendar, episodes=episodes)
    if not native.empty:
        native = native[native["nowcast_date"].isin(common)]
    tables = [score(empirical, "empirical")]
    if not native.empty:
        tables.append(score(native, "native"))
    out = pd.concat([t for t in tables if not t.empty], ignore_index=True)
    return out.sort_values(["episode", "source", "pinball"]).reset_index(drop=True)
