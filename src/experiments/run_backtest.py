from __future__ import annotations
import argparse
import hashlib
import importlib.metadata as importlib_metadata
import json
import logging
import platform
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from src.data import alfred_client, features
from src.data.info_set import nowcast_calendar, second_release_target
from src.models.econ_baselines import (
    BridgeNowcaster,
    DFMNowcaster,
    Forecast,
    MIDASNowcaster,
)
from src.models.ml_baselines import ML_MODEL_REGISTRY
from src.models.short_sample import (
    FILL_REGISTRY,
    AR1Nowcaster,
    MeanNowcaster,
    RidgeBridgeNowcaster,
)
from src.models.tsfm_models import TSFM_REGISTRY

logger = logging.getLogger(__name__)
ECON_MODEL_REGISTRY = {
    "bridge": BridgeNowcaster,
    "midas": MIDASNowcaster,
    "dfm": DFMNowcaster,
    "mean": MeanNowcaster,
    "ar1": AR1Nowcaster,
    "ridge_bridge": RidgeBridgeNowcaster,
}
PRED_SCHEMA_COLUMNS = [
    "nowcast_date",
    "target_quarter",
    "yhat",
    "yq10",
    "yq50",
    "yq90",
    "model",
    "variant",
    "run_id",
]
TRACKED_PACKAGES = [
    "pandas",
    "numpy",
    "scipy",
    "scikit-learn",
    "statsmodels",
    "torch",
    "xgboost",
    "transformers",
    "chronos-forecasting",
    "gluonts",
    "peft",
    "timesfm",
    "jax",
    "lag-llama",
]


def load_config(path: str) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f) or {}
    parent_path = cfg.pop("extends", None)
    if not parent_path:
        return cfg
    parent = load_config(parent_path)
    for key, value in cfg.items():
        if isinstance(value, dict) and isinstance(parent.get(key), dict):
            parent[key] = {**parent[key], **value}
        else:
            parent[key] = value
    return parent


def config_hash(cfg: dict) -> str:
    return hashlib.sha1(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:12]


def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass


def package_versions() -> dict[str, str]:
    versions = {"python": platform.python_version(), "platform": platform.platform()}
    for name in TRACKED_PACKAGES:
        try:
            versions[name] = importlib_metadata.version(name)
        except importlib_metadata.PackageNotFoundError:
            versions[name] = "not installed"
    try:
        import torch

        versions["torch_threads"] = str(torch.get_num_threads())
    except ImportError:
        pass
    return versions


def run_download(cfg: dict, out: Path) -> dict:
    if _is_oecd(cfg):
        return _run_download_oecd(cfg)
    cache_dir = Path(cfg.get("cache_dir", "data/raw")) / "fred"
    coverage = alfred_client.download_panel(cfg, cache_dir=cache_dir)
    target_id = cfg.get("target", {}).get("fred_id", "GDPC1")
    processed_dir = Path(cfg.get("processed_dir", "data/processed"))
    second_release_target(target_id, cache_dir=cache_dir, output_dir=processed_dir)
    rows = [{"fred_id": series_id, **stats} for series_id, stats in coverage.items()]
    coverage_df = pd.DataFrame(rows).sort_values("fred_id")
    coverage_path = Path(cfg.get("coverage_csv", "results/m0_data_coverage.csv"))
    coverage_path.parent.mkdir(parents=True, exist_ok=True)
    coverage_df.to_csv(coverage_path, index=False)
    logger.info("Coverage table (%d series) -> %s", len(coverage_df), coverage_path)
    return coverage


def _is_oecd(data_cfg: dict) -> bool:
    return data_cfg.get("source") == "oecd_rtdb"


def _calendar_for(cfg: dict, data_cfg: dict) -> pd.DataFrame:
    sample = data_cfg["sample"]
    if _is_oecd(data_cfg):
        from src.data import oecd_panel

        target = pd.read_csv(
            Path(data_cfg["processed_dir"]) / "target_second_release.csv",
            parse_dates=["obs_date", "first_release", "second_release_vintage"],
        )
        editions = oecd_panel.gdp_matrix(data_cfg["country"]).columns
        return oecd_panel.calendar(
            target, editions, sample["nowcast_start"], sample["nowcast_end"]
        )
    return nowcast_calendar(
        sample["nowcast_start"],
        sample["nowcast_end"],
        weeks_before_release=cfg.get("nowcast", {}).get("weeks_before_release", 13),
        series_id=data_cfg["target"]["fred_id"],
        cache_dir=Path(data_cfg.get("cache_dir", "data/raw")) / "fred",
    )


def _matrices_for(data_cfg: dict) -> dict[str, pd.DataFrame]:
    monthly_ids = [s["fred_id"] for s in data_cfg["series"] if s.get("freq") == "M"]
    if _is_oecd(data_cfg):
        from src.data import oecd_panel

        return oecd_panel.indicator_matrices(data_cfg["country"], monthly_ids)
    return features.load_indicator_matrices(
        monthly_ids,
        cache_dir=Path(data_cfg.get("cache_dir", "data/raw")) / "fred",
        download_opts=alfred_client.download_options(data_cfg),
    )


def _run_download_oecd(cfg: dict) -> dict:
    from src.data import oecd_panel, oecd_rtdb

    country = cfg["country"]
    oecd_rtdb.download(country, "B1GQ_Q", "Q")
    for series in cfg["series"]:
        oecd_rtdb.download(country, series["fred_id"], series.get("freq", "M"))
    target = oecd_panel.second_release_target(oecd_panel.gdp_matrix(country))
    processed_dir = Path(cfg["processed_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)
    target.to_csv(processed_dir / "target_second_release.csv", index=False)
    shares = oecd_panel.coverage(country)
    logger.info(
        "OECD %s: %d target quarters -> %s", country, len(target), processed_dir
    )
    return {"country": country, "n_target_quarters": len(target), "coverage": shares}


def _load_target(processed_dir: Path) -> tuple[pd.Series, pd.Series]:
    df = pd.read_csv(
        processed_dir / "target_second_release.csv",
        index_col="obs_date",
        parse_dates=["obs_date", "second_release_vintage"],
    )
    return (df["gdp_growth_qoq_saar"], df["second_release_vintage"])


class PredictionWriter:

    def __init__(self, preds_dir: Path, run_id: str):
        self.dir = preds_dir
        self.dir.mkdir(parents=True, exist_ok=True)
        self.run_id = run_id
        self._buffers: dict[str, list[dict]] = {}
        self._existing: dict[str, set] = {}

    def _key(self, model: str, variant: str) -> str:
        return f"{model}__{variant}" if variant else model

    def covered(self, model: str, variant: str) -> set:
        key = self._key(model, variant)
        if key not in self._existing:
            path = self.dir / f"{key}.parquet"
            if path.exists():
                prior = pd.read_parquet(path)
                self._existing[key] = set(
                    zip(
                        pd.to_datetime(prior["nowcast_date"]),
                        pd.to_datetime(prior["target_quarter"]),
                    )
                )
            else:
                self._existing[key] = set()
        return self._existing[key]

    def add(self, model: str, variant: str, row: dict) -> None:
        self._buffers.setdefault(self._key(model, variant), []).append(
            {**row, "model": model, "variant": variant, "run_id": self.run_id}
        )

    def flush(self) -> dict[str, int]:
        written = {}
        for key, rows in self._buffers.items():
            if not rows:
                continue
            frame = pd.DataFrame(rows).reindex(columns=PRED_SCHEMA_COLUMNS)
            path = self.dir / f"{key}.parquet"
            if path.exists():
                frame = pd.concat([pd.read_parquet(path), frame], ignore_index=True)
            frame = frame.drop_duplicates(
                subset=["model", "variant", "nowcast_date", "target_quarter"],
                keep="last",
            )
            frame.to_parquet(path, index=False)
            written[key] = len(frame)
            logger.info("Wrote %d predictions -> %s", len(frame), path)
        self._buffers.clear()
        return written


def _forecast_row(t, quarter, forecast) -> dict:
    return {
        "nowcast_date": t,
        "target_quarter": quarter,
        "yhat": forecast.mean,
        "yq10": forecast.q10,
        "yq50": forecast.q50,
        "yq90": forecast.q90,
    }


def _months_of(quarter: pd.Timestamp) -> pd.DatetimeIndex:
    return pd.date_range(quarter, periods=3, freq="MS")


def build_econ_models(econ_spec) -> dict:
    if isinstance(econ_spec, dict):
        params_by_name = {k: dict(v or {}) for k, v in econ_spec.items()}
    else:
        params_by_name = {name: {} for name in econ_spec}
    models = {}
    for name, params in params_by_name.items():
        base = params.pop("base", name)
        if base not in ECON_MODEL_REGISTRY:
            raise KeyError(f"models.econ.{name}: unknown estimator {base!r}")
        models[name] = ECON_MODEL_REGISTRY[base](**params)
    return models


def finetune_grid(
    mode: str, budgets: list[int], learning_rates: list[float]
) -> list[tuple[int, float, str]]:
    grid = []
    for steps in budgets:
        rates = learning_rates if steps > 0 else learning_rates[:1]
        for lr in rates:
            variant = f"{mode}_steps{steps}"
            if len(learning_rates) > 1 and steps > 0:
                variant = f"{variant}_lr{lr:g}"
            grid.append((steps, lr, variant))
    return grid


def _complete_ragged_panel(
    wrapper, monthly_panel: pd.DataFrame, target_quarter: pd.Timestamp
) -> pd.DataFrame:
    months = _months_of(target_quarter)
    if monthly_panel.index.max() < months[-1]:
        monthly_panel = monthly_panel.reindex(
            pd.date_range(monthly_panel.index.min(), months[-1], freq="MS")
        )
    block = monthly_panel.reindex(months)
    completed = monthly_panel.copy()
    by_horizon: dict[int, list[str]] = {}
    for column in monthly_panel.columns:
        missing = block[column].isna().to_numpy()
        if not missing.any():
            continue
        last_known = monthly_panel[column].last_valid_index()
        if last_known is None or last_known >= months[-1]:
            continue
        horizon = (
            (months[-1].year - last_known.year) * 12
            + months[-1].month
            - last_known.month
        )
        if horizon <= 0:
            continue
        by_horizon.setdefault(horizon, []).append(column)
    for horizon, columns in by_horizon.items():
        histories = []
        for column in columns:
            series = monthly_panel[column].dropna()
            histories.append(series.to_numpy(dtype=float))
        paths = wrapper.forecast_paths(histories, horizon)
        for row, column in enumerate(columns):
            last_known = monthly_panel[column].last_valid_index()
            future_index = pd.date_range(
                last_known + pd.DateOffset(months=1), periods=horizon, freq="MS"
            )
            values = paths[row]
            if not np.isfinite(values).all():
                continue
            for month, value in zip(future_index, values):
                if month not in months:
                    continue
                if month in completed.index and pd.isna(completed.loc[month, column]):
                    completed.loc[month, column] = value
    return completed


def _steps_ahead(y_train: pd.Series, target_quarter: pd.Timestamp) -> int:
    released = y_train.dropna()
    if released.empty:
        return 1
    last = released.index[-1].to_period("Q")
    return max(1, (pd.Timestamp(target_quarter).to_period("Q") - last).n)


def _quarterly_through(monthly_panel: pd.DataFrame, target_quarter) -> pd.DataFrame:
    quarterly = features.quarterly_aggregate(monthly_panel)
    return quarterly.loc[quarterly.index <= pd.Timestamp(target_quarter)]


def _window_start(target_quarter, window_quarters: int | None, train_start):
    start = pd.Timestamp(train_start)
    if window_quarters:
        start = max(
            start,
            pd.Timestamp(target_quarter)
            - pd.DateOffset(months=3 * int(window_quarters)),
        )
    return start


def _fill_target_quarter(
    monthly_panel: pd.DataFrame, target_quarter, forecasts: pd.DataFrame | None
) -> pd.DataFrame:
    months = _months_of(target_quarter)
    panel = monthly_panel
    if panel.index.max() < months[-1]:
        panel = panel.reindex(pd.date_range(panel.index.min(), months[-1], freq="MS"))
    else:
        panel = panel.copy()
    if forecasts is None or forecasts.empty:
        return panel
    for row in forecasts.itertuples(index=False):
        month = pd.Timestamp(row.month)
        if (
            month in months
            and row.series in panel.columns
            and pd.isna(panel.loc[month, row.series])
            and np.isfinite(row.forecast)
        ):
            panel.loc[month, row.series] = row.forecast
    return panel


def _covariate_nowcast(wrapper, monthly_panel, target_quarter, y_train):
    released = y_train.dropna()
    if released.empty:
        return Forecast(mean=float("nan"))
    covariates = features.quarterly_covariates(monthly_panel, target_quarter)

    def univariate() -> Forecast:
        return wrapper.predict(released, horizon=_steps_ahead(released, target_quarter))

    if covariates.empty:
        return univariate()
    history_quarters = released.index.intersection(covariates.index)
    future_quarters = covariates.index[covariates.index > released.index[-1]]
    if len(history_quarters) < 8 or len(future_quarters) == 0:
        return Forecast(mean=float("nan"))
    past = covariates.loc[history_quarters]
    future = covariates.loc[future_quarters]
    usable = past.columns[past.notna().all() & future.notna().all()]
    if len(usable) == 0:
        return univariate()
    return wrapper.forecast_with_covariates(
        released.loc[history_quarters].to_numpy(dtype=float),
        past[usable],
        future[usable],
        horizon=len(future_quarters),
    )


def run_backtest(
    cfg: dict, out: Path, run_id: str, families: list[str], ablation: str | None = None
) -> dict:
    data_cfg = load_config(cfg["data_config"])
    Path(data_cfg.get("cache_dir", "data/raw")) / "fred"
    processed_dir = Path(data_cfg.get("processed_dir", "data/processed"))
    seed = cfg.get("seed", 42)
    sample = data_cfg["sample"]
    cfg.get("nowcast", {}).get("weeks_before_release", 13)
    calendar = _calendar_for(cfg, data_cfg)
    train_start = pd.Timestamp(sample.get("train_start", "1900-01-01"))
    [s["fred_id"] for s in data_cfg["series"] if s.get("freq") == "M"]
    alfred_client.download_options(data_cfg)
    matrices = _matrices_for(data_cfg)
    y_all, release_dates = _load_target(processed_dir)
    suffix = f"_{ablation}" if ablation else ""
    writer = PredictionWriter(Path(cfg.get("output_dir", "results")) / "preds", run_id)
    window_quarters = cfg.get("training_window_quarters")
    econ_spec = cfg.get("models", {}).get("econ", []) if "econ" in families else []
    econ_models = build_econ_models(econ_spec)
    econ_cadence = cfg.get("refit_every_quarters", {}).get("econ", 1)
    ml_cfg = cfg.get("models", {}).get("ml", {}) if "ml" in families else {}
    ml_seeds = [seed, *[s for s in cfg.get("ml_seeds", []) if s != seed]]
    ml_models = {
        (name, s): ML_MODEL_REGISTRY[name](
            seed=s, **{k: v for k, v in (params or {}).items()}
        )
        for name, params in ml_cfg.items()
        if name in ML_MODEL_REGISTRY
        for s in ml_seeds
    }

    def _ml_variant(s: int) -> str:
        return "" if s == seed else f"seed{s}"

    tsfm_models, tsfm_unavailable = ({}, [])
    strategies_by_model: dict[str, list[str]] = {}
    strategies = cfg.get("models", {}).get("tsfm_frequency_strategy", ["aggregate_q"])
    if "tsfm" in families:
        for name, params in (cfg.get("models", {}).get("tsfm") or {}).items():
            if name not in TSFM_REGISTRY:
                continue
            params = dict(params or {})
            if params.pop("use_timegpt", False):
                logger.warning("TimeGPT is disabled; skipping")
            modes = params.pop("modes", ["zero_shot"])
            if "zero_shot" not in modes:
                continue
            kwargs = {
                k: v for k, v in params.items() if k in {"repo", "checkpoint", "device"}
            }
            cls = TSFM_REGISTRY[name]
            if not cls.available():
                tsfm_unavailable.append(name)
                logger.warning(
                    "TSFM %s is not available in this environment; skipping", name
                )
                continue
            tsfm_models[name] = cls(mode="zero_shot", **kwargs)
            chosen = list(params.get("strategies", strategies))
            if "covariates" in chosen and (not cls.supports_covariates):
                raise ValueError(
                    f"models.tsfm.{name}: strategy 'covariates' requested but {cls.__name__} does not accept covariates"
                )
            strategies_by_model[name] = chosen
    all_models = cfg.get("models", {})
    econ_cfg = all_models.get("econ")
    bridge_params = (
        dict(econ_cfg.get("bridge") or {}) if isinstance(econ_cfg, dict) else {}
    )
    bridge_params = {k: v for k, v in bridge_params.items() if k != "base"}
    bridge_for_tsfm = {name: BridgeNowcaster(**bridge_params) for name in tsfm_models}
    fill_spec = all_models.get("fill") or {} if "fill" in families else {}
    fill_models = {
        name: FILL_REGISTRY[name](**params or {}) for name, params in fill_spec.items()
    }
    bridge_for_fill = {name: BridgeNowcaster(**bridge_params) for name in fill_models}
    started = time.perf_counter()
    flush_every = int(cfg.get("flush_every_dates", 25))
    last_refit: dict[str, pd.Timestamp] = {}
    n_dates = 0
    for row in calendar.itertuples(index=False):
        t = pd.Timestamp(row.nowcast_date)
        target_quarter = pd.Timestamp(row.target_quarter)
        slot = (t, target_quarter)
        pending_econ = [
            n for n in econ_models if slot not in writer.covered(n + suffix, "")
        ]
        pending_ml = [
            key
            for key in ml_models
            if slot not in writer.covered(key[0] + suffix, _ml_variant(key[1]))
        ]
        pending_tsfm = [
            n
            for n in tsfm_models
            if any(
                (
                    slot not in writer.covered(n + suffix, s)
                    for s in strategies_by_model[n]
                )
            )
        ]
        pending_fill = [
            n
            for n in fill_models
            if slot not in writer.covered(n + suffix, "masked_blocks")
        ]
        if not (pending_econ or pending_ml or pending_tsfm or pending_fill):
            continue
        n_dates += 1
        if n_dates % flush_every == 0:
            writer.flush()
            logger.info(
                "%d/%d nowcast dates done (%s), %.0f s elapsed",
                n_dates,
                len(calendar),
                t.date(),
                time.perf_counter() - started,
            )
        monthly_panel = features.monthly_panel_at(
            t.date(),
            matrices,
            data_cfg,
            ablation=ablation,
            target_quarter=target_quarter,
        )
        first_month = _window_start(target_quarter, window_quarters, train_start)
        monthly_panel = monthly_panel.loc[monthly_panel.index >= first_month]
        quarterly_panel = _quarterly_through(monthly_panel, target_quarter)
        known = (
            (y_all.index < target_quarter)
            & (release_dates <= t)
            & (y_all.index >= first_month)
        )
        y_train = y_all[known]
        past_quarters = quarterly_panel.index[quarterly_panel.index < target_quarter]
        for name in pending_econ:
            model = econ_models[name]
            if econ_cadence == 0:
                due = True
            else:
                due = last_refit.get(name) != target_quarter
            if isinstance(model, DFMNowcaster):
                if len(y_train) >= model.min_obs:
                    y_for_dfm = pd.concat(
                        [y_train, pd.Series([np.nan], index=[target_quarter])]
                    )
                    model.fit(monthly_panel, y_for_dfm)
                forecast = model.predict(monthly_panel)
            elif isinstance(model, MIDASNowcaster):
                if due:
                    model.fit(monthly_panel, y_train, target_quarter=target_quarter)
                    last_refit[name] = target_quarter
                forecast = model.predict(monthly_panel)
            else:
                if due:
                    model.fit(quarterly_panel.loc[past_quarters], y_train)
                    last_refit[name] = target_quarter
                forecast = model.predict(quarterly_panel)
            writer.add(name + suffix, "", _forecast_row(t, target_quarter, forecast))
        if pending_ml:
            design = features.ml_design_matrix(
                monthly_panel, target_quarter, y_train, impute=cfg.get("impute", "locf")
            )
            train = design.loc[design.index < target_quarter]
            for key in pending_ml:
                name, model_seed = key
                model = ml_models[key]
                model.fit(train, y_train)
                forecast = model.predict(design)
                writer.add(
                    name + suffix,
                    _ml_variant(model_seed),
                    _forecast_row(t, target_quarter, forecast),
                )
        for name in pending_tsfm:
            wrapper = tsfm_models[name]
            for strategy in strategies_by_model[name]:
                if (t, target_quarter) in writer.covered(name + suffix, strategy):
                    continue
                if strategy == "aggregate_q":
                    forecast = wrapper.predict(
                        y_train, horizon=_steps_ahead(y_train, target_quarter)
                    )
                elif strategy == "masked_blocks":
                    completed = _complete_ragged_panel(
                        wrapper, monthly_panel, target_quarter
                    )
                    completed_q = _quarterly_through(completed, target_quarter)
                    bridge = bridge_for_tsfm[name]
                    bridge.fit(completed_q.loc[past_quarters], y_train)
                    forecast = bridge.predict(completed_q)
                elif strategy == "covariates":
                    forecast = _covariate_nowcast(
                        wrapper, monthly_panel, target_quarter, y_train
                    )
                else:
                    raise ValueError(f"Unknown frequency strategy: {strategy!r}")
                writer.add(
                    name + suffix, strategy, _forecast_row(t, target_quarter, forecast)
                )
        for name in pending_fill:
            completed = _complete_ragged_panel(
                fill_models[name], monthly_panel, target_quarter
            )
            completed_q = _quarterly_through(completed, target_quarter)
            bridge = bridge_for_fill[name]
            bridge.fit(completed_q.loc[past_quarters], y_train)
            writer.add(
                name + suffix,
                "masked_blocks",
                _forecast_row(t, target_quarter, bridge.predict(completed_q)),
            )
    written = writer.flush()
    compute = {
        f"{name}{suffix}": wrapper.stats.as_dict()
        for name, wrapper in tsfm_models.items()
    }
    return {
        "n_nowcast_dates": n_dates,
        "n_calendar_rows": len(calendar),
        "seconds": time.perf_counter() - started,
        "written": written,
        "compute": compute,
        "tsfm_unavailable": tsfm_unavailable,
        "ablation": ablation,
    }


def run_finetune_budget(cfg: dict, out: Path, run_id: str) -> dict:
    data_cfg = load_config(cfg["data_config"])
    Path(data_cfg.get("cache_dir", "data/raw")) / "fred"
    processed_dir = Path(data_cfg.get("processed_dir", "data/processed"))
    sample = data_cfg["sample"]
    calendar = _calendar_for(cfg, data_cfg)
    y_all, release_dates = _load_target(processed_dir)
    train_start = pd.Timestamp(sample.get("train_start", "1900-01-01"))
    tsfm_cfg = cfg.get("models", {}).get("tsfm", {}) or {}
    budgets = cfg.get("finetune_budget_steps", [0])
    learning_rates = cfg.get("finetune_learning_rates", [0.0001])
    cadence = cfg.get("refit_every_quarters", {}).get("tsfm_ft", 4)
    writer = PredictionWriter(Path(cfg.get("output_dir", "results")) / "preds", run_id)
    import gc
    from src.models.tsfm_models import ChronosWrapper

    def _release(model_wrapper) -> None:
        model_wrapper._pipeline = None
        gc.collect()

    rows, compute = ([], {})
    for name, params in tsfm_cfg.items():
        params = dict(params or {})
        modes = [m for m in params.pop("modes", []) if m.endswith("_ft")]
        if name != "chronos" or not modes or (not ChronosWrapper.available()):
            continue
        repo = params.get("repo", "amazon/chronos-bolt-base")
        for mode in modes:
            for steps, lr, variant in finetune_grid(mode, budgets, learning_rates):
                wrapper = ChronosWrapper(repo=repo, mode=mode)
                totals = {"n_calls": 0, "seconds": 0.0, "peak_rss_mb": 0.0}
                last_refit = None
                for row in calendar.itertuples(index=False):
                    t = pd.Timestamp(row.nowcast_date)
                    quarter = pd.Timestamp(row.target_quarter)
                    if (t, quarter) in writer.covered(name, variant):
                        continue
                    known = (
                        (y_all.index < quarter)
                        & (release_dates <= t)
                        & (y_all.index >= train_start)
                    )
                    y_train = y_all[known].dropna()
                    if len(y_train) < 12:
                        continue
                    if (
                        last_refit is None
                        or (quarter.to_period("Q") - last_refit.to_period("Q")).n
                        >= cadence
                    ):
                        stats = wrapper.stats.as_dict()
                        totals["n_calls"] += stats["n_calls"]
                        totals["seconds"] += stats["seconds"]
                        totals["peak_rss_mb"] = max(
                            totals["peak_rss_mb"], stats["peak_rss_mb"]
                        )
                        totals["finetune_seconds"] = totals.get(
                            "finetune_seconds", 0.0
                        ) + stats["extra"].get("finetune_seconds", 0.0)
                        _release(wrapper)
                        wrapper = ChronosWrapper(repo=repo, mode=mode)
                        try:
                            info = wrapper.finetune(
                                [y_train.to_numpy(dtype=float)],
                                steps=steps,
                                lora=mode == "lora_ft",
                                lr=lr,
                                seed=cfg.get("seed", 42),
                            )
                        except Exception as exc:
                            logger.error(
                                "Fine-tuning %s %s steps=%d at %s failed: %s",
                                name,
                                mode,
                                steps,
                                t.date(),
                                exc,
                            )
                            info = {
                                "steps": 0,
                                "seconds": 0.0,
                                "final_loss": float("nan"),
                                "error": str(exc),
                            }
                        rows.append(
                            {
                                "model": name,
                                "mode": mode,
                                "steps": steps,
                                "lr": lr,
                                "refit_date": t,
                                "n_train": len(y_train),
                                **info,
                            }
                        )
                        last_refit = quarter
                    forecast = wrapper.predict(
                        y_train, horizon=_steps_ahead(y_train, quarter)
                    )
                    writer.add(name, variant, _forecast_row(t, quarter, forecast))
                writer.flush()
                logger.info("Fine-tuning variant %s:%s done", name, variant)
                stats = wrapper.stats.as_dict()
                totals["n_calls"] += stats["n_calls"]
                totals["seconds"] += stats["seconds"]
                totals["peak_rss_mb"] = max(totals["peak_rss_mb"], stats["peak_rss_mb"])
                totals["finetune_seconds"] = totals.get(
                    "finetune_seconds", 0.0
                ) + stats["extra"].get("finetune_seconds", 0.0)
                compute[f"{name}:{variant}"] = {
                    "n_calls": totals["n_calls"],
                    "seconds": totals["seconds"],
                    "peak_rss_mb": totals["peak_rss_mb"],
                    "extra": {"finetune_seconds": totals.get("finetune_seconds", 0.0)},
                }
    writer.flush()
    budget_log = pd.DataFrame(rows)
    if not budget_log.empty:
        results_dir = Path(cfg.get("output_dir", "results"))
        budget_log.to_csv(results_dir / "m4_finetune_budget.csv", index=False)
    return {"compute": compute, "n_finetunes": len(budget_log)}


def run_finetune_panel(cfg: dict, out: Path, run_id: str) -> dict:
    data_cfg = load_config(cfg["data_config"])
    Path(data_cfg.get("cache_dir", "data/raw")) / "fred"
    processed_dir = Path(data_cfg.get("processed_dir", "data/processed"))
    sample = data_cfg["sample"]
    calendar = _calendar_for(cfg, data_cfg)
    y_all, release_dates = _load_target(processed_dir)
    train_start = pd.Timestamp(sample.get("train_start", "1900-01-01"))
    [s["fred_id"] for s in data_cfg["series"] if s.get("freq") == "M"]
    matrices = _matrices_for(data_cfg)
    import gc
    from src.models.tsfm_models import ChronosWrapper

    params = dict((cfg.get("models", {}).get("tsfm", {}) or {}).get("chronos") or {})
    if "lora_panel" not in params.get("modes", []) or not ChronosWrapper.available():
        return {"skipped": "chronos lora_panel not configured or not installed"}
    repo = params.get("repo", "amazon/chronos-bolt-base")
    budgets = cfg.get("finetune_budget_steps", [0])
    learning_rates = cfg.get("finetune_learning_rates", [0.0001])
    cadence = cfg.get("refit_every_quarters", {}).get("tsfm_ft", 4)
    horizon = int(cfg.get("finetune_panel_horizon", 3))
    writer = PredictionWriter(Path(cfg.get("output_dir", "results")) / "preds", run_id)
    rows, compute = ([], {})
    for steps, lr, variant in finetune_grid("lora_panel", budgets, learning_rates):
        wrapper = ChronosWrapper(repo=repo, mode="lora_panel")
        bridge = BridgeNowcaster()
        finetune_seconds, last_refit = (0.0, None)
        for row in calendar.itertuples(index=False):
            t = pd.Timestamp(row.nowcast_date)
            quarter = pd.Timestamp(row.target_quarter)
            if (t, quarter) in writer.covered("chronos", variant):
                continue
            known = (
                (y_all.index < quarter)
                & (release_dates <= t)
                & (y_all.index >= train_start)
            )
            y_train = y_all[known].dropna()
            if len(y_train) < 12:
                continue
            monthly_panel = features.monthly_panel_at(
                t.date(), matrices, data_cfg, target_quarter=quarter
            )
            if (
                last_refit is None
                or (quarter.to_period("Q") - last_refit.to_period("Q")).n >= cadence
            ):
                finetune_seconds += wrapper.stats.extra.get("finetune_seconds", 0.0)
                wrapper._pipeline = None
                gc.collect()
                wrapper = ChronosWrapper(repo=repo, mode="lora_panel")
                histories = [
                    monthly_panel[c].dropna().to_numpy(dtype=float)
                    for c in monthly_panel.columns
                ] + [y_train.to_numpy(dtype=float)]
                info = wrapper.finetune(
                    histories,
                    steps=steps,
                    lora=True,
                    lr=lr,
                    prediction_length=horizon,
                    seed=cfg.get("seed", 42),
                )
                rows.append(
                    {
                        "model": "chronos",
                        "mode": "lora_panel",
                        "steps": steps,
                        "lr": lr,
                        "refit_date": t,
                        "n_series": len(histories),
                        "n_points": int(sum((len(h) for h in histories))),
                        **info,
                    }
                )
                last_refit = quarter
            completed = _complete_ragged_panel(wrapper, monthly_panel, quarter)
            completed_q = _quarterly_through(completed, quarter)
            bridge.fit(completed_q.loc[completed_q.index < quarter], y_train)
            writer.add(
                "chronos",
                variant,
                _forecast_row(t, quarter, bridge.predict(completed_q)),
            )
        writer.flush()
        stats = wrapper.stats.as_dict()
        compute[f"chronos:{variant}"] = {
            **stats,
            "extra": {
                "finetune_seconds": finetune_seconds
                + stats["extra"].get("finetune_seconds", 0.0)
            },
        }
        logger.info("Panel fine-tuning variant chronos:%s done", variant)
    budget_log = pd.DataFrame(rows)
    if not budget_log.empty:
        results_dir = Path(cfg.get("output_dir", "results"))
        budget_log.to_csv(results_dir / "m4_finetune_panel_budget.csv", index=False)
    return {"compute": compute, "n_finetunes": len(budget_log)}


def run_select_dfm(cfg: dict, out: Path, config_path: str = "") -> dict:
    import itertools
    from statsmodels.tsa.statespace.dynamic_factor_mq import DynamicFactorMQ

    data_cfg = load_config(cfg["data_config"])
    Path(data_cfg.get("cache_dir", "data/raw")) / "fred"
    processed_dir = Path(data_cfg.get("processed_dir", "data/processed"))
    sample = data_cfg["sample"]
    selection = cfg.get("dfm_selection", {})
    grid_k = selection.get("k_factors", [1, 2, 3])
    grid_p = selection.get("factor_orders", [1, 2])
    criterion = selection.get("criterion", "bic")
    maxiter = selection.get("maxiter", 200)
    [s["fred_id"] for s in data_cfg["series"] if s.get("freq") == "M"]
    matrices = _matrices_for(data_cfg)
    y_all, release_dates = _load_target(processed_dir)
    cutoff = pd.Timestamp(sample["nowcast_start"]) - pd.Timedelta(days=1)
    train_start = pd.Timestamp(sample.get("train_start", "1900-01-01"))
    panel = features.monthly_panel_at(cutoff.date(), matrices, data_cfg)
    y = y_all[(release_dates <= cutoff) & (y_all.index >= train_start)]
    min_series_obs = (
        cfg.get("models", {}).get("econ", {}).get("dfm", {}).get("min_series_obs", 24)
    )
    counts = panel.notna().sum()
    X = panel[counts[counts >= min_series_obs].index].copy()
    X.index = pd.PeriodIndex(X.index, freq="M")
    Y = y.copy()
    Y.index = pd.PeriodIndex(Y.index, freq="Q")
    rows = []
    for k, order in itertools.product(grid_k, grid_p):
        started = time.perf_counter()
        try:
            res = DynamicFactorMQ(
                X,
                endog_quarterly=Y.rename("target").to_frame(),
                factors=k,
                factor_orders=order,
                standardize=True,
            ).fit(disp=False, maxiter=maxiter)
            rows.append(
                {
                    "k_factors": k,
                    "factor_order": order,
                    "llf": float(res.llf),
                    "aic": float(res.aic),
                    "bic": float(res.bic),
                    "n_params": len(res.params),
                    "seconds": time.perf_counter() - started,
                }
            )
        except Exception as exc:
            logger.error("DFM candidate k=%d p=%d failed: %s", k, order, exc)
    table = pd.DataFrame(rows).sort_values(criterion).reset_index(drop=True)
    results_dir = Path(cfg.get("output_dir", "results"))
    results_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(results_dir / "m1_dfm_specification.csv", index=False)
    winner = table.iloc[0] if len(table) else None
    configured = cfg.get("models", {}).get("econ", {}).get("dfm", {})
    matches = bool(
        winner is not None
        and int(winner["k_factors"]) == int(configured.get("k_factors", 1))
        and (int(winner["factor_order"]) == int(configured.get("factor_order", 1)))
    )
    if winner is not None and (not matches):
        logger.warning(
            "Configured DFM (k=%s, p=%s) is NOT the %s winner (k=%d, p=%d): update models.econ.dfm in %s",
            configured.get("k_factors"),
            configured.get("factor_order"),
            criterion.upper(),
            int(winner["k_factors"]),
            int(winner["factor_order"]),
            config_path or "the experiment config",
        )
    return {
        "selection_sample_end": str(cutoff.date()),
        "n_quarters": len(y),
        "n_series": int(X.shape[1]),
        "criterion": criterion,
        "winner": (
            None
            if winner is None
            else {
                "k_factors": int(winner["k_factors"]),
                "factor_order": int(winner["factor_order"]),
            }
        ),
        "configured_benchmark_matches_winner": matches,
    }


def run_combine(cfg: dict, out: Path, run_id: str) -> dict:
    from src.eval import metrics
    from src.models.combination import DEFAULT_POOL, METHODS, combine

    data_cfg = load_config(cfg["data_config"])
    Path(data_cfg.get("cache_dir", "data/raw")) / "fred"
    processed_dir = Path(data_cfg.get("processed_dir", "data/processed"))
    data_cfg["sample"]
    calendar = _calendar_for(cfg, data_cfg)
    y_all, release_dates = _load_target(processed_dir)
    settings = cfg.get("combination", {})
    pool = tuple(settings.get("pool", DEFAULT_POOL))
    methods = tuple(settings.get("methods", METHODS))
    results_dir = Path(cfg.get("output_dir", "results"))
    preds = metrics.comparison_set(metrics.load_predictions(results_dir))
    preds = preds[preds["model"] != "combo"]
    combos = combine(
        preds,
        y_all,
        release_dates,
        calendar,
        pool=pool,
        methods=methods,
        min_obs=settings.get("min_obs", 8),
        run_id=run_id,
    )
    preds_dir = results_dir / "preds"
    written = {}
    for method, frame in combos.groupby("variant"):
        path = preds_dir / f"combo__{method}.parquet"
        frame.reindex(columns=PRED_SCHEMA_COLUMNS).to_parquet(path, index=False)
        written[method] = len(frame)
    return {"pool": list(pool), "methods": list(methods), "written": written}


def run_switch(cfg: dict, out: Path, run_id: str) -> dict:
    from src.data.info_set import vintage_matrix
    from src.eval import metrics
    from src.experiments.outputs import zero_shot_tsfm_labels
    from src.models.switching import sahm_signal, switch

    data_cfg = load_config(cfg["data_config"])
    cache_dir = Path(data_cfg.get("cache_dir", "data/raw")) / "fred"
    data_cfg["sample"]
    calendar = _calendar_for(cfg, data_cfg)
    settings = cfg.get("switching", {})
    series_id = settings.get("sahm_series", "UNRATE")
    matrix = vintage_matrix(
        series_id,
        cache_dir=cache_dir,
        **alfred_client.download_options(data_cfg).get(series_id, {}),
    )
    signal = sahm_signal(
        calendar["nowcast_date"],
        matrix,
        series_id=series_id,
        threshold=settings.get("sahm_threshold", 0.5),
    )
    results_dir = Path(cfg.get("output_dir", "results"))
    (results_dir / "eval").mkdir(parents=True, exist_ok=True)
    signal.to_csv(results_dir / "eval" / "sahm_signal.csv", index=False)
    preds = metrics.comparison_set(metrics.load_predictions(results_dir))
    preds = preds[~preds["model"].isin(["switch", "combo"])]
    labels = metrics._model_label(preds)
    alternatives = settings.get("alternatives", "zero_shot_tsfm")
    if alternatives == "zero_shot_tsfm":
        alternatives = zero_shot_tsfm_labels(labels)
    alternatives = [*alternatives, *settings.get("references", [])]
    switched = switch(
        preds,
        signal,
        alternatives,
        stress_model=settings.get("stress_model", "dfm"),
        run_id=run_id,
    )
    preds_dir = results_dir / "preds"
    written = {}
    for variant, frame in switched.groupby("variant"):
        name = variant.replace(":", "-")
        frame.reindex(columns=PRED_SCHEMA_COLUMNS).to_parquet(
            preds_dir / f"switch__{name}.parquet", index=False
        )
        written[variant] = len(frame)
    return {
        "stress_dates": int(signal["stress"].sum()),
        "n_dates": len(signal),
        "written": written,
    }


def run_components(
    cfg: dict, out: Path, run_id: str, models: list[str] | None = None
) -> dict:
    from src.eval.component import (
        ar_forecast,
        first_releases,
        forecast_rows,
        ragged_tasks,
    )

    data_cfg = load_config(cfg["data_config"])
    Path(data_cfg.get("cache_dir", "data/raw")) / "fred"
    data_cfg["sample"]
    calendar = _calendar_for(cfg, data_cfg)
    [s["fred_id"] for s in data_cfg["series"] if s.get("freq") == "M"]
    matrices = _matrices_for(data_cfg)
    settings = cfg.get("component_forecasts", {})
    names = models or [*settings.get("tsfm", []), "ar"]
    folder = Path(cfg.get("output_dir", "results")) / "eval" / "components"
    folder.mkdir(parents=True, exist_ok=True)
    outturn_path = folder / "first_releases.parquet"
    if not outturn_path.exists():
        outturns = pd.concat(
            {sid: first_releases(m, sid, data_cfg) for sid, m in matrices.items()},
            names=["series", "month"],
        ).rename("truth")
        outturns.reset_index().to_parquet(outturn_path, index=False)
    tsfm_cfg = cfg.get("models", {}).get("tsfm", {}) or {}
    written = {}
    for name in names:
        path = folder / f"{name}.parquet"
        if path.exists():
            written[name] = "exists"
            continue
        wrapper = None
        if name != "ar":
            params = dict(tsfm_cfg.get(name) or {})
            kwargs = {
                k: v for k, v in params.items() if k in {"repo", "checkpoint", "device"}
            }
            wrapper = TSFM_REGISTRY[name](mode="zero_shot", **kwargs)
        rows = []
        started = time.perf_counter()
        for i, row in enumerate(calendar.itertuples(index=False), start=1):
            t = pd.Timestamp(row.nowcast_date)
            quarter = pd.Timestamp(row.target_quarter)
            panel = features.monthly_panel_at(
                t.date(), matrices, data_cfg, target_quarter=quarter
            )
            tasks = ragged_tasks(panel, quarter)
            if not tasks:
                continue
            if wrapper is None:
                paths = [
                    ar_forecast(
                        task["history"],
                        task["horizon"],
                        max_lags=settings.get("ar_max_lags", 12),
                    )
                    for task in tasks
                ]
                ordered = tasks
            else:
                by_horizon: dict[int, list[dict]] = {}
                for task in tasks:
                    by_horizon.setdefault(task["horizon"], []).append(task)
                ordered, paths = ([], [])
                for horizon, group in by_horizon.items():
                    block = wrapper.forecast_paths(
                        [g["history"] for g in group], horizon
                    )
                    ordered += group
                    paths += list(block)
            for record in forecast_rows(ordered, name, paths):
                rows.append({"nowcast_date": t, "target_quarter": quarter, **record})
            if i % 100 == 0:
                logger.info(
                    "components %s: %d/%d dates, %.0f s",
                    name,
                    i,
                    len(calendar),
                    time.perf_counter() - started,
                )
        pd.DataFrame(rows).to_parquet(path, index=False)
        written[name] = len(rows)
        logger.info("components %s: %d forecasts -> %s", name, len(rows), path)
    return {"written": written}


def run_hybrid(
    cfg: dict, out: Path, run_id: str, sources: list[str] | None = None
) -> dict:
    data_cfg = load_config(cfg["data_config"])
    Path(data_cfg.get("cache_dir", "data/raw")) / "fred"
    processed_dir = Path(data_cfg.get("processed_dir", "data/processed"))
    sample = data_cfg["sample"]
    calendar = _calendar_for(cfg, data_cfg)
    train_start = pd.Timestamp(sample.get("train_start", "1900-01-01"))
    [s["fred_id"] for s in data_cfg["series"] if s.get("freq") == "M"]
    matrices = _matrices_for(data_cfg)
    y_all, release_dates = _load_target(processed_dir)
    params = dict(cfg["models"]["econ"]["dfm"])
    params.pop("base", None)
    results_dir = Path(cfg.get("output_dir", "results"))
    components = results_dir / "eval" / "components"
    sources = sources or cfg.get("hybrid", {}).get("sources", [])
    (results_dir / "preds").mkdir(parents=True, exist_ok=True)
    written = {}
    for source in sources:
        path = results_dir / "preds" / f"hybrid_dfm__{source}.parquet"
        if path.exists():
            written[source] = "exists"
            continue
        stored = pd.read_parquet(components / f"{source}.parquet")
        by_date = {
            key: group
            for key, group in stored.groupby(["nowcast_date", "target_quarter"])
        }
        model = DFMNowcaster(**params)
        rows, started = ([], time.perf_counter())
        for i, row in enumerate(calendar.itertuples(index=False), start=1):
            t = pd.Timestamp(row.nowcast_date)
            quarter = pd.Timestamp(row.target_quarter)
            panel = features.monthly_panel_at(
                t.date(), matrices, data_cfg, target_quarter=quarter
            )
            panel = _fill_target_quarter(panel, quarter, by_date.get((t, quarter)))
            known = (
                (y_all.index < quarter)
                & (release_dates <= t)
                & (y_all.index >= train_start)
            )
            y_train = y_all[known]
            if len(y_train) >= model.min_obs:
                model.fit(
                    panel, pd.concat([y_train, pd.Series([np.nan], index=[quarter])])
                )
            forecast = model.predict(panel)
            rows.append(
                {
                    **_forecast_row(t, quarter, forecast),
                    "model": "hybrid_dfm",
                    "variant": source,
                    "run_id": run_id,
                }
            )
            if i % 100 == 0:
                logger.info(
                    "hybrid %s: %d/%d dates, %.0f s",
                    source,
                    i,
                    len(calendar),
                    time.perf_counter() - started,
                )
        pd.DataFrame(rows).reindex(columns=PRED_SCHEMA_COLUMNS).to_parquet(
            path, index=False
        )
        written[source] = len(rows)
        logger.info("hybrid %s: %d predictions -> %s", source, len(rows), path)
    return {"written": written}


def run_evaluate(cfg: dict, out: Path) -> dict:
    from src.eval import metrics
    from src.eval.dm_test import dm_table
    from src.eval.mcs import mcs_table

    data_cfg = load_config(cfg["data_config"])
    Path(data_cfg.get("cache_dir", "data/raw")) / "fred"
    data_cfg["sample"]
    calendar = _calendar_for(cfg, data_cfg)
    results_dir = Path(cfg.get("output_dir", "results"))
    preds = metrics.load_predictions(results_dir)
    target = metrics.load_target(data_cfg.get("processed_dir", "data/processed"))
    evaluation = cfg.get("evaluation", {})
    episodes = {k: tuple(v) for k, v in (evaluation.get("episodes") or {}).items()}
    eval_dir = results_dir / "eval"
    eval_dir.mkdir(parents=True, exist_ok=True)
    real_time = metrics.comparison_set(preds)
    errors = metrics.error_table(
        real_time, target, calendar=calendar, episodes=episodes, benchmark="dfm"
    )
    errors.to_csv(eval_dir / "error_table.csv", index=False)
    ablation = metrics.ablation_decomposition(preds, target, calendar=calendar)
    if ablation.empty:
        ablation = metrics.ablation_table(
            preds, target, suffix="_balanced_panel", calendar=calendar
        )
    ablation.to_csv(eval_dir / "ablation.csv", index=False)
    profile = metrics.cycle_profile(real_time, target, calendar=calendar)
    profile.to_csv(eval_dir / "cycle_profile.csv", index=False)
    dm = dm_table(
        real_time,
        target,
        benchmark="dfm",
        calendar=calendar,
        hac_lags=evaluation.get("dm_hac_lags", 4),
    )
    dm.to_csv(eval_dir / "dm_tests.csv", index=False)
    from src.experiments.outputs import pairwise_test_table

    prespecified = pairwise_test_table(
        real_time, target, evaluation, calendar, episodes
    )
    if not prespecified.empty:
        prespecified.to_csv(eval_dir / "prespecified_tests.csv", index=False)
    confidence_set = mcs_table(
        real_time,
        target,
        alpha=evaluation.get("mcs_alpha", 0.1),
        B=evaluation.get("mcs_bootstrap", 2000),
        calendar=calendar,
        seed=cfg.get("seed", 42),
    )
    confidence_set.to_csv(eval_dir / "mcs.csv", index=False)
    from src.eval.density import density_table

    processed_dir = data_cfg.get("processed_dir", "data/processed")
    density = density_table(
        preds,
        target,
        metrics.load_release_dates(processed_dir),
        calendar,
        episodes=episodes,
    )
    density.to_csv(eval_dir / "density.csv", index=False)
    manifests = [
        json.loads(p.read_text()) for p in sorted(results_dir.glob("*/manifest.json"))
    ]
    efficiency = metrics.efficiency_table(manifests, preds)
    efficiency.to_csv(eval_dir / "efficiency.csv", index=False)
    from src.data import nyfed as nyfed_data

    try:
        staff_nowcast = nyfed_data.load_staff_nowcast()
    except FileNotFoundError:
        staff_nowcast = None
    nyfed = metrics.nyfed_comparison(
        preds, calendar=calendar, nyfed=staff_nowcast, target=target
    )
    nyfed.to_csv(results_dir / "m1_dfm_vs_nyfed.csv", index=False)
    nyfed_table = metrics.nyfed_summary(nyfed)
    nyfed_table.to_csv(results_dir / "m1_nyfed_summary.csv", index=False)
    m1_test = (
        nyfed_table[nyfed_table["is_m1_test"].astype(bool)]
        if "is_m1_test" in nyfed_table
        else nyfed_table
    )
    return {
        "n_predictions": len(preds),
        "n_models": int(preds.groupby(["model", "variant"]).ngroups),
        "eval_dir": str(eval_dir),
        "nyfed_rho_realtime_v1": (
            float(m1_test["rho"].iloc[0]) if len(m1_test) else None
        ),
    }


def run_tables(cfg: dict, out: Path) -> dict:
    from src.experiments import outputs

    return outputs.build_all(cfg)


STAGES = (
    "download",
    "select-dfm",
    "combine",
    "switch",
    "components",
    "hybrid",
    "all",
    "backtest",
    "finetune",
    "finetune-panel",
    "evaluate",
    "tables",
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--stage", required=True, choices=STAGES)
    parser.add_argument(
        "--ablation", default=None, choices=[None, "balanced_panel", "final_vintage"]
    )
    parser.add_argument(
        "--families",
        default="econ,ml,tsfm",
        help="comma-separated subset of econ,ml,tsfm",
    )
    parser.add_argument(
        "--models",
        default=None,
        help="components/hybrid stages only: comma-separated subset (e.g. chronos,ar)",
    )
    parser.add_argument("--log-level", default="INFO")
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    cfg = load_config(args.config)
    set_seeds(cfg.get("seed", 42))
    families = [f.strip() for f in args.families.split(",") if f.strip()]
    tag = f"_{args.ablation}" if args.ablation else ""
    run_id = f"{args.stage}{tag}_{config_hash(cfg)}"
    out = Path(cfg.get("output_dir", "results")) / run_id
    out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    if args.stage == "download":
        summary = {"coverage": run_download(cfg, out)}
    elif args.stage in {"all", "backtest"}:
        summary = run_backtest(cfg, out, run_id, families, ablation=args.ablation)
        if args.stage == "all" and (not args.ablation):
            summary["finetune"] = run_finetune_budget(cfg, out, run_id)
            summary["evaluate"] = run_evaluate(cfg, out)
    elif args.stage == "combine":
        summary = run_combine(cfg, out, run_id)
    elif args.stage == "switch":
        summary = run_switch(cfg, out, run_id)
    elif args.stage == "components":
        chosen = [m.strip() for m in (args.models or "").split(",") if m.strip()]
        summary = run_components(cfg, out, run_id, models=chosen or None)
    elif args.stage == "hybrid":
        chosen = [m.strip() for m in (args.models or "").split(",") if m.strip()]
        summary = run_hybrid(cfg, out, run_id, sources=chosen or None)
    elif args.stage == "select-dfm":
        summary = run_select_dfm(cfg, out, config_path=args.config)
    elif args.stage == "finetune":
        summary = run_finetune_budget(cfg, out, run_id)
    elif args.stage == "finetune-panel":
        summary = run_finetune_panel(cfg, out, run_id)
    elif args.stage == "evaluate":
        summary = run_evaluate(cfg, out)
    else:
        summary = run_tables(cfg, out)
    manifest = {
        "run_id": run_id,
        "stage": args.stage,
        "ablation": args.ablation,
        "families": families,
        "config_path": args.config,
        "config_hash": config_hash(cfg),
        "seed": cfg.get("seed", 42),
        "started_at": datetime.now(tz=timezone.utc).isoformat(),
        "duration_seconds": time.perf_counter() - started,
        "versions": package_versions(),
        "summary": summary,
        "compute": summary.get("compute", {}),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    logger.info("Stage %s finished in %.1fs", args.stage, manifest["duration_seconds"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
