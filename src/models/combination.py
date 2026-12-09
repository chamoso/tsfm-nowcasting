from __future__ import annotations
import logging
import numpy as np
import pandas as pd
from src.eval.recursive import PastErrors, error_frame

logger = logging.getLogger(__name__)
DEFAULT_POOL = (
    "dfm",
    "bridge",
    "midas",
    "random_forest",
    "xgboost",
    "lstm",
    "chronos:aggregate_q",
    "chronos:masked_blocks",
    "lagllama:aggregate_q",
    "lagllama:masked_blocks",
)
METHODS = ("mean", "median", "invmse", "best")


def combine(
    preds: pd.DataFrame,
    target: pd.Series,
    release_dates: pd.Series,
    calendar: pd.DataFrame,
    pool: tuple[str, ...] = DEFAULT_POOL,
    methods: tuple[str, ...] = METHODS,
    min_obs: int = 8,
    run_id: str = "",
) -> pd.DataFrame:
    unknown = sorted(set(pool) - set(_labels(preds)))
    if unknown:
        raise KeyError(f"combination pool members without predictions: {unknown}")
    labelled = preds.assign(label=_labels(preds))
    members = labelled[labelled["label"].isin(pool)]
    wide = members.pivot_table(
        index=["nowcast_date", "target_quarter"], columns="label", values="yhat"
    ).dropna(how="any")[list(pool)]
    errors = error_frame(members, target, release_dates, calendar=calendar)
    history = PastErrors(errors, min_obs=min_obs)
    horizon = _horizons(wide.index, calendar)
    rows = []
    for (t, quarter), forecasts in wide.iterrows():
        past = history.at(t, horizon=horizon.get((t, quarter)))
        mse = past.groupby("label")["error"].apply(lambda e: float(np.mean(e**2)))
        counts = past.groupby("label").size()
        trusted = bool(len(mse) == len(pool) and counts.min() >= min_obs)
        values = forecasts.to_numpy(dtype=float)
        for method in methods:
            rows.append(
                {
                    "nowcast_date": t,
                    "target_quarter": quarter,
                    "yhat": _combine_one(method, values, pool, mse, trusted),
                    "yq10": None,
                    "yq50": None,
                    "yq90": None,
                    "model": "combo",
                    "variant": method,
                    "run_id": run_id,
                }
            )
    return pd.DataFrame(rows)


def _combine_one(method, values, pool, mse, trusted) -> float:
    if method == "mean":
        return float(np.mean(values))
    if method == "median":
        return float(np.median(values))
    if not trusted:
        return float(np.mean(values))
    losses = mse.reindex(list(pool)).to_numpy(dtype=float)
    if method == "invmse":
        weights = 1.0 / np.maximum(losses, 1e-12)
        return float(np.dot(weights / weights.sum(), values))
    if method == "best":
        return float(values[int(np.argmin(losses))])
    raise ValueError(f"unknown combination method {method!r}")


def _labels(frame: pd.DataFrame) -> pd.Series:
    variant = frame["variant"].fillna("")
    return pd.Series(
        np.where(variant == "", frame["model"], frame["model"] + ":" + variant),
        index=frame.index,
    )


def _horizons(index: pd.MultiIndex, calendar: pd.DataFrame) -> dict:
    release = (
        calendar.drop_duplicates("target_quarter")
        .set_index("target_quarter")["release_date"]
        .astype("datetime64[ns]")
    )
    out = {}
    for t, quarter in index:
        if quarter in release.index:
            out[t, quarter] = int(np.ceil((release[quarter] - t).days / 7))
    return out
