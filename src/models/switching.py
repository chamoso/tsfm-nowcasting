from __future__ import annotations
from datetime import date
import numpy as np
import pandas as pd
from src.data.info_set import information_set_from_matrices

SAHM_THRESHOLD = 0.5


def sahm_indicator(unemployment: pd.Series) -> float:
    u = pd.Series(unemployment, dtype=float).dropna()
    if len(u) < 15:
        return float("nan")
    ma3 = u.rolling(3).mean()
    return float(ma3.iloc[-1] - ma3.iloc[-13:-1].min())


def sahm_signal(
    nowcast_dates,
    unemployment_matrix: pd.DataFrame,
    series_id: str = "UNRATE",
    threshold: float = SAHM_THRESHOLD,
) -> pd.DataFrame:
    rows = []
    for t in sorted(set(pd.to_datetime(list(nowcast_dates)))):
        known = information_set_from_matrices(
            date(t.year, t.month, t.day), {series_id: unemployment_matrix}
        )
        value = sahm_indicator(known[series_id]) if series_id in known else np.nan
        rows.append(
            {
                "nowcast_date": t,
                "sahm": value,
                "stress": bool(np.isfinite(value) and value >= threshold),
            }
        )
    return pd.DataFrame(rows)


def _labels(frame: pd.DataFrame) -> pd.Series:
    variant = frame["variant"].fillna("")
    return pd.Series(
        np.where(variant == "", frame["model"], frame["model"] + ":" + variant),
        index=frame.index,
    )


def switch(
    preds: pd.DataFrame,
    signal: pd.DataFrame,
    alternatives: list[str],
    stress_model: str = "dfm",
    run_id: str = "",
) -> pd.DataFrame:
    labelled = preds.assign(label=_labels(preds))
    stress = signal.set_index("nowcast_date")["stress"]
    base = labelled[labelled["label"] == stress_model].set_index(
        ["nowcast_date", "target_quarter"]
    )
    frames = []
    for alternative in alternatives:
        other = labelled[labelled["label"] == alternative].set_index(
            ["nowcast_date", "target_quarter"]
        )
        common = base.index.intersection(other.index)
        if common.empty:
            continue
        on = stress.reindex(common.get_level_values("nowcast_date")).fillna(False)
        on = on.to_numpy(dtype=bool)
        chosen = pd.concat([base.loc[common[on]], other.loc[common[~on]]]).sort_index()
        out = chosen.reset_index()[["nowcast_date", "target_quarter", "yhat"]]
        frames.append(
            out.assign(
                yq10=np.nan,
                yq50=np.nan,
                yq90=np.nan,
                model="switch",
                variant=alternative,
                run_id=run_id,
            )
        )
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
