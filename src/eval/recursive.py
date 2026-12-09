from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd
from src.eval.metrics import attach_errors


def error_frame(
    preds: pd.DataFrame,
    target: pd.Series,
    release_dates: pd.Series,
    calendar: pd.DataFrame | None = None,
) -> pd.DataFrame:
    scored = attach_errors(preds, target, calendar=calendar)
    variant = scored["variant"].fillna("")
    scored["label"] = np.where(
        variant == "", scored["model"], scored["model"] + ":" + variant
    )
    scored["known_from"] = scored["target_quarter"].map(release_dates)
    scored = scored.dropna(subset=["error", "known_from"])
    return scored[
        [
            "label",
            "nowcast_date",
            "target_quarter",
            "yhat",
            "error",
            "weeks_to_release",
            "known_from",
        ]
    ].reset_index(drop=True)


@dataclass
class PastErrors:
    frame: pd.DataFrame
    min_obs: int = 8

    def __post_init__(self) -> None:
        self.frame = self.frame.sort_values("known_from").reset_index(drop=True)
        self._known = self.frame["known_from"].to_numpy(dtype="datetime64[ns]")

    def at(self, t: pd.Timestamp, horizon: int | None = None) -> pd.DataFrame:
        cutoff = np.searchsorted(self._known, np.datetime64(pd.Timestamp(t)), "right")
        known = self.frame.iloc[:cutoff]
        if horizon is None or known.empty:
            return known
        same = known[known["weeks_to_release"] == horizon]
        if len(same) and same.groupby("label").size().min() >= self.min_obs:
            return same
        return known
