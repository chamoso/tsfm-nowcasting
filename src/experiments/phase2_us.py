from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
from src.eval import metrics
from src.eval.dm_test import dm_test
from src.experiments.phase2_eval import apply_failure_rule
from src.experiments.run_backtest import _calendar_for, _load_target, load_config

REGIMES = {
    "expanding": ("results", None),
    "w20": ("results_scarcity/w20", 20),
    "w40": ("results_scarcity/w40", 40),
}
MODELS = [
    "mean",
    "ar1",
    "ridge_bridge",
    "ar:masked_blocks",
    "bridge",
    "midas",
    "dfm",
    "chronos:masked_blocks",
    "chronos2:masked_blocks",
    "lagllama:masked_blocks",
    "timesfm:masked_blocks",
    "chronos:aggregate_q",
    "chronos2:aggregate_q",
    "lagllama:aggregate_q",
    "timesfm:aggregate_q",
]


def us_against_mean() -> pd.DataFrame:
    cfg = load_config("configs/experiment_us.yaml")
    data_cfg = load_config(cfg["data_config"])
    calendar = _calendar_for(cfg, data_cfg)
    target, releases = _load_target(Path(data_cfg["processed_dir"]))
    train_start = pd.Timestamp(data_cfg["sample"].get("train_start", "1900-01-01"))
    episodes = {k: tuple(v) for k, v in cfg["evaluation"]["episodes"].items()}
    rows = []
    for regime, (phase1_dir, window) in REGIMES.items():
        preds = pd.concat(
            [
                metrics.comparison_set(metrics.load_predictions(phase1_dir)),
                metrics.load_predictions(f"results_phase2_us/{regime}"),
            ],
            ignore_index=True,
        )
        preds = preds[
            pd.Series(metrics._model_label(preds), index=preds.index).isin(MODELS)
        ]
        fixed = apply_failure_rule(preds, target, releases, window, train_start)
        scored = metrics.attach_errors(
            fixed.drop(columns=["label", "replaced"]),
            target,
            calendar=calendar,
            episodes=episodes,
        )
        scored["label"] = metrics._model_label(scored)
        wide = scored.pivot_table(
            index=["nowcast_date", "target_quarter"], columns="label", values="error"
        ).dropna()
        episode = (
            scored.drop_duplicates(["nowcast_date", "target_quarter"])
            .set_index(["nowcast_date", "target_quarter"])["episode"]
            .reindex(wide.index)
        )
        replaced = fixed.groupby("label")["replaced"].sum()
        for name, mask in (("calm", episode == "normal"), ("full", episode.notna())):
            cell = wide[mask.to_numpy()]
            quarters = cell.index.get_level_values("target_quarter")
            rmse = np.sqrt((cell**2).mean())
            for label in MODELS:
                if label not in cell:
                    continue
                stat, p = (np.nan, np.nan)
                if label != "mean":
                    stat, p = dm_test(
                        cell[label], cell["mean"], hac_lags=4, clusters=quarters
                    )
                rows.append(
                    {
                        "regime": regime,
                        "episode": name,
                        "model": label,
                        "n": len(cell),
                        "n_quarters": quarters.nunique(),
                        "rmse": float(rmse[label]),
                        "ratio_to_mean": float(rmse[label] / rmse["mean"]),
                        "dm_vs_mean": float(stat),
                        "p_vs_mean": float(p),
                        "replaced": int(replaced.get(label, 0)),
                    }
                )
    out = pd.DataFrame(rows)
    Path("results_phase2_us").mkdir(exist_ok=True)
    out.to_csv("results_phase2_us/us_against_mean.csv", index=False)
    return out


if __name__ == "__main__":
    table = us_against_mean()
    print(table[table["episode"] == "calm"].round(3).to_string(index=False))
