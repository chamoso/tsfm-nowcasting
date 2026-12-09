from __future__ import annotations
import numpy as np
import pandas as pd
from src.eval.component import ar_forecast
from src.models.econ_baselines import Forecast

RIDGE_GRID = (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)
AR1_MIN_OBS = 6


class MeanNowcaster:

    def __init__(self, min_obs: int = 1):
        self.min_obs = min_obs
        self._mean = float("nan")

    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        y = y.dropna()
        self._mean = float(y.mean()) if len(y) >= self.min_obs else float("nan")

    def predict(self, X: pd.DataFrame) -> Forecast:
        return Forecast(mean=self._mean)


class AR1Nowcaster:

    def __init__(self, min_obs: int = AR1_MIN_OBS):
        self.min_obs = min_obs
        self._y = pd.Series(dtype=float)
        self._beta: tuple[float, float] | None = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        self._y = y.dropna()
        self._beta = None
        values = self._y.to_numpy(dtype=float)
        if len(values) < self.min_obs:
            return
        lagged, current = (values[:-1], values[1:])
        design = np.column_stack([np.ones(len(lagged)), lagged])
        beta, *_ = np.linalg.lstsq(design, current, rcond=None)
        self._beta = (float(beta[0]), float(beta[1]))

    def predict(self, X: pd.DataFrame) -> Forecast:
        if self._y.empty:
            return Forecast(mean=float("nan"))
        if self._beta is None:
            return Forecast(mean=float(self._y.mean()))
        last = self._y.index[-1].to_period("Q")
        target = pd.Timestamp(X.index[-1]).to_period("Q")
        steps = max(1, (target - last).n)
        value = float(self._y.iloc[-1])
        for _ in range(steps):
            value = self._beta[0] + self._beta[1] * value
        return Forecast(mean=float(value))


def ridge_loo_fit(
    X: np.ndarray, y: np.ndarray, grid=RIDGE_GRID
) -> tuple[float, np.ndarray, float]:
    n, k = X.shape
    y_mean = float(y.mean())
    yc = y - y_mean
    u, s, vt = np.linalg.svd(X, full_matrices=False)
    uty = u.T @ yc
    best = None
    for multiplier in grid:
        penalty = multiplier * k
        shrink = s**2 / (s**2 + penalty)
        fitted = u @ (shrink * uty)
        leverage = u**2 @ shrink + 1.0 / n
        loo = (yc - fitted) / np.clip(1.0 - leverage, 1e-08, None)
        score = float(loo @ loo)
        if best is None or score < best[0]:
            beta = vt.T @ (s / (s**2 + penalty) * uty)
            best = (score, beta, penalty)
    return (y_mean, best[1], best[2])


class RidgeBridgeNowcaster:

    def __init__(self, min_obs: int = 12):
        self.min_obs = min_obs
        self._X = pd.DataFrame()
        self._y = pd.Series(dtype=float)

    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        y = y.dropna()
        self._X = X.reindex(y.index)
        self._y = y

    def predict(self, X: pd.DataFrame) -> Forecast:
        if self._y.empty or X.empty:
            return Forecast(mean=float("nan"))
        current = X.iloc[-1]
        previous = X.iloc[-2] if len(X) >= 2 else current * np.nan
        row = current.where(current.notna(), previous)
        enough = self._X.notna().sum() >= self.min_obs
        columns = [c for c in self._X.columns if enough[c] and pd.notna(row.get(c))]
        if not columns:
            return Forecast(mean=float("nan"))
        train = self._X[columns].dropna()
        if len(train) < self.min_obs:
            return Forecast(mean=float("nan"))
        mean, scale = (train.mean(), train.std(ddof=0))
        columns = [c for c in columns if scale[c] > 0]
        if not columns:
            return Forecast(mean=float("nan"))
        z = ((train[columns] - mean[columns]) / scale[columns]).to_numpy(dtype=float)
        intercept, beta, _ = ridge_loo_fit(
            z, self._y.loc[train.index].to_numpy(dtype=float)
        )
        z_row = ((row[columns] - mean[columns]) / scale[columns]).to_numpy(dtype=float)
        return Forecast(mean=float(intercept + z_row @ beta))


class _NoStats:

    def as_dict(self) -> dict:
        return {"n_calls": 0, "seconds": 0.0, "peak_rss_mb": 0.0, "extra": {}}


class ARFill:

    def __init__(self, max_lags: int = 12, min_obs: int = 36):
        self.max_lags = max_lags
        self.min_obs = min_obs
        self.stats = _NoStats()

    def forecast_paths(self, histories: list[np.ndarray], horizon: int) -> np.ndarray:
        out = np.full((len(histories), horizon), np.nan, dtype=float)
        for i, history in enumerate(histories):
            out[i] = ar_forecast(history, horizon, self.max_lags, self.min_obs)
        return out


class LastValueFill:

    def __init__(self) -> None:
        self.stats = _NoStats()

    def forecast_paths(self, histories: list[np.ndarray], horizon: int) -> np.ndarray:
        out = np.full((len(histories), horizon), np.nan, dtype=float)
        for i, history in enumerate(histories):
            y = np.asarray(history, dtype=float)
            y = y[np.isfinite(y)]
            if len(y):
                out[i] = y[-1]
        return out


class HistoricalMeanFill:

    def __init__(self, min_obs: int = 12):
        self.min_obs = min_obs
        self.stats = _NoStats()

    def forecast_paths(self, histories: list[np.ndarray], horizon: int) -> np.ndarray:
        out = np.full((len(histories), horizon), np.nan, dtype=float)
        for i, history in enumerate(histories):
            y = np.asarray(history, dtype=float)
            y = y[np.isfinite(y)]
            if len(y) >= self.min_obs:
                out[i] = y.mean()
        return out


FILL_REGISTRY = {"ar": ARFill, "last": LastValueFill, "histmean": HistoricalMeanFill}
