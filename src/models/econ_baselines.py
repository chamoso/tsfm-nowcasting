from __future__ import annotations
import logging
from dataclasses import dataclass
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class Forecast:
    mean: float
    q10: float | None = None
    q50: float | None = None
    q90: float | None = None


def _ols_fit(y: np.ndarray, X: np.ndarray) -> tuple[np.ndarray, float]:
    n = len(y)
    design = np.column_stack([np.ones(n), X])
    beta, _, _, _ = np.linalg.lstsq(design, y, rcond=None)
    resid = y - design @ beta
    sse = float(resid @ resid)
    k = design.shape[1]
    sigma2 = max(sse / n, 1e-12)
    bic = n * np.log(sigma2) + k * np.log(n)
    return (beta, bic)


class BridgeNowcaster:
    name = "bridge"

    def __init__(self, min_obs: int = 12):
        self.min_obs = min_obs
        self._specs: dict[str, tuple[list[str], np.ndarray]] = {}

    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        self._specs = {}
        y = y.dropna()
        x_lag1 = X.shift(1)
        for col in X.columns:
            df = pd.DataFrame({"y": y, "x0": X[col], "x1": x_lag1[col]})
            df = df.reindex(y.index).dropna()
            if len(df) < self.min_obs:
                continue
            best = None
            for cols in (["x0"], ["x0", "x1"]):
                beta, bic = _ols_fit(df["y"].to_numpy(), df[cols].to_numpy())
                if best is None or bic < best[1]:
                    best = (cols, bic, beta)
            cols, _, beta = best
            self._specs[col] = (cols, beta)

    def predict(self, X: pd.DataFrame) -> Forecast:
        if not self._specs or X.empty:
            return Forecast(mean=float("nan"))
        current = X.iloc[-1]
        prev = X.iloc[-2] if len(X) >= 2 else current * np.nan
        preds = []
        for col, (cols, beta) in self._specs.items():
            x0 = current.get(col)
            if pd.isna(x0):
                x0 = prev.get(col)
            x1 = prev.get(col)
            feats = {"x0": x0, "x1": x1}
            values = [feats[c] for c in cols]
            if any((pd.isna(v) for v in values)):
                continue
            preds.append(float(beta[0] + np.dot(beta[1:], values)))
        return Forecast(mean=float(np.mean(preds)) if preds else float("nan"))


def _almon_weights(n_lags: int, theta1: float, theta2: float) -> np.ndarray:
    k = np.arange(n_lags)[::-1]
    w = np.exp(theta1 * k + theta2 * k**2)
    return w / w.sum()


class MIDASNowcaster:
    name = "midas"

    def __init__(
        self,
        n_lags: int = 9,
        min_obs: int = 12,
        pool: str = "per_indicator",
        max_indicators: int | None = None,
    ):
        self.n_lags = n_lags
        self.min_obs = min_obs
        self.pool = pool
        self.max_indicators = max_indicators
        self._specs: dict[str, tuple[int, np.ndarray]] = {}
        self._theta: np.ndarray | None = None
        self._edge: int | None = None
        self._target: pd.Timestamp | None = None
        self._mu: pd.Series | None = None
        self._sigma: pd.Series | None = None

    def _standardize(self, X: pd.DataFrame) -> pd.DataFrame:
        return (X - self._mu) / self._sigma

    def _diffusion_index(self, X: pd.DataFrame) -> pd.Series:
        return self._standardize(X).mean(axis=1)

    def _edge_of(self, series: pd.Series) -> int | None:
        last = series.last_valid_index()
        if last is None:
            return None
        months = (last.year - self._target.year) * 12 + last.month - self._target.month
        return min(int(months), 2)

    def _window(self, series: pd.Series, quarter: pd.Timestamp, edge: int):
        end = pd.Timestamp(quarter) + pd.DateOffset(months=edge)
        window = series.loc[:end].iloc[-self.n_lags :]
        if len(window) < self.n_lags or window.index[-1] != end or window.isna().any():
            return None
        return window.to_numpy(dtype=float)

    def _windows(self, series: pd.Series, y: pd.Series, edge: int):
        rows, targets = ([], [])
        for quarter, y_val in y.dropna().items():
            if quarter >= self._target:
                continue
            window = self._window(series, quarter, edge)
            if window is None:
                continue
            rows.append(window)
            targets.append(y_val)
        return (np.asarray(rows), np.asarray(targets))

    def _fit_one(self, x_arr: np.ndarray, y_arr: np.ndarray) -> np.ndarray | None:
        if len(y_arr) < self.min_obs:
            return None
        from scipy.optimize import minimize

        def sse(params: np.ndarray) -> float:
            const, beta, th1, th2 = params
            weights = _almon_weights(self.n_lags, th1, th2)
            return float(np.sum((y_arr - (const + beta * (x_arr @ weights))) ** 2))

        best = None
        for start in (
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 1.0, -0.1, 0.0],
            [0.0, 1.0, 0.1, -0.01],
        ):
            res = minimize(sse, x0=start, method="Nelder-Mead")
            if best is None or res.fun < best.fun:
                best = res
        null_sse = float(np.sum((y_arr - y_arr.mean()) ** 2))
        return best.x if best.fun < null_sse else None

    def fit(self, X: pd.DataFrame, y: pd.Series, target_quarter) -> None:
        self._target = pd.Timestamp(target_quarter)
        history = X.loc[X.index < self._target]
        self._mu = history.mean()
        self._sigma = history.std().replace(0, np.nan)
        self._specs, self._theta, self._edge = ({}, None, None)
        if self.pool == "diffusion_index":
            index = self._diffusion_index(X)
            edge = self._edge_of(index)
            if edge is None:
                return
            x_arr, y_arr = self._windows(index, y, edge)
            self._theta = self._fit_one(x_arr, y_arr) if len(y_arr) else None
            self._edge = edge
            return
        standardized = self._standardize(X)
        columns = list(standardized.columns)[: self.max_indicators]
        for column in columns:
            edge = self._edge_of(standardized[column])
            if edge is None:
                continue
            x_arr, y_arr = self._windows(standardized[column], y, edge)
            if not len(y_arr):
                continue
            theta = self._fit_one(x_arr, y_arr)
            if theta is not None:
                self._specs[column] = (edge, theta)

    def _predict_one(self, series: pd.Series, edge: int, theta: np.ndarray) -> float:
        window = self._window(series, self._target, edge)
        if window is None:
            return float("nan")
        const, beta, th1, th2 = theta
        weights = _almon_weights(self.n_lags, th1, th2)
        return float(const + beta * float(window @ weights))

    def predict(self, X: pd.DataFrame) -> Forecast:
        if self._target is None:
            return Forecast(mean=float("nan"))
        if self.pool == "diffusion_index":
            if self._theta is None:
                return Forecast(mean=float("nan"))
            value = self._predict_one(self._diffusion_index(X), self._edge, self._theta)
            return Forecast(mean=value)
        if not self._specs:
            return Forecast(mean=float("nan"))
        standardized = self._standardize(X)
        preds = [
            self._predict_one(standardized[column], edge, theta)
            for column, (edge, theta) in self._specs.items()
            if column in standardized
        ]
        preds = [v for v in preds if np.isfinite(v)]
        return Forecast(mean=float(np.mean(preds)) if preds else float("nan"))


class DFMNowcaster:
    name = "dfm"

    def __init__(
        self,
        k_factors: int = 1,
        factor_order: int = 1,
        min_obs: int = 24,
        maxiter: int = 100,
        min_series_obs: int = 24,
    ):
        self.k_factors = k_factors
        self.factor_order = factor_order
        self.min_obs = min_obs
        self.maxiter = maxiter
        self.min_series_obs = min_series_obs
        self.dropped_series: list[str] = []
        self._forecast = Forecast(mean=float("nan"))

    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        self._forecast = Forecast(mean=float("nan"))
        if y.dropna().shape[0] < self.min_obs or y.empty:
            return
        target_quarter = pd.Period(y.index[-1], freq="Q")
        counts = X.notna().sum()
        usable = counts[counts >= self.min_series_obs].index
        self.dropped_series = [c for c in X.columns if c not in usable]
        if self.dropped_series:
            logger.debug(
                "DFM at %s: dropping %d series with < %d observations: %s",
                target_quarter,
                len(self.dropped_series),
                self.min_series_obs,
                ", ".join(self.dropped_series),
            )
        if len(usable) < 2:
            logger.warning("DFM at %s: fewer than 2 usable series", target_quarter)
            return
        X = X[usable]
        from statsmodels.tsa.statespace.dynamic_factor_mq import DynamicFactorMQ

        X = X.copy()
        X.index = pd.PeriodIndex(X.index, freq="M")
        y = y.copy()
        y.index = pd.PeriodIndex(y.index, freq="Q")
        try:
            model = DynamicFactorMQ(
                X,
                endog_quarterly=y.rename("target").to_frame(),
                factors=self.k_factors,
                factor_orders=self.factor_order,
                standardize=True,
            )
            res = model.fit(disp=False, maxiter=self.maxiter)
            smoothed = res.predict()["target"].sort_index()
            closing_month = target_quarter.asfreq("M", "end")
            if closing_month in smoothed.index:
                self._forecast = Forecast(mean=float(smoothed.loc[closing_month]))
            else:
                logger.warning(
                    "DFM: %s missing from the smoothed target path", closing_month
                )
        except Exception as exc:
            logger.warning("DFM fit failed: %s", exc)
            self._forecast = Forecast(mean=float("nan"))

    def predict(self, X: pd.DataFrame) -> Forecast:
        return self._forecast
