import numpy as np
import pandas as pd
import pytest
from src.experiments.phase2 import pooled_bridge_nowcasts
from src.models.short_sample import (
    AR1Nowcaster,
    ARFill,
    MeanNowcaster,
    RidgeBridgeNowcaster,
    ridge_loo_fit,
)


def _quarters(n, start="2000-01-01"):
    return pd.date_range(start, periods=n, freq="QS")


def test_mean_is_the_window_mean():
    y = pd.Series([1.0, 2.0, 6.0], index=_quarters(3))
    model = MeanNowcaster()
    model.fit(pd.DataFrame(index=y.index), y)
    assert model.predict(pd.DataFrame(index=_quarters(4))).mean == pytest.approx(3.0)


def test_ar1_iterates_from_the_last_released_quarter():
    index = _quarters(40)
    values = [1.0]
    for _ in range(39):
        values.append(0.5 + 0.6 * values[-1])
    y = pd.Series(values, index=index)
    model = AR1Nowcaster()
    model.fit(pd.DataFrame(index=index), y)
    one = model.predict(pd.DataFrame(index=_quarters(41))).mean
    two = model.predict(pd.DataFrame(index=_quarters(42))).mean
    assert one == pytest.approx(0.5 + 0.6 * values[-1])
    assert two == pytest.approx(0.5 + 0.6 * (0.5 + 0.6 * values[-1]))


def test_ar1_falls_back_to_the_mean_on_a_short_history():
    y = pd.Series([1.0, 3.0], index=_quarters(2))
    model = AR1Nowcaster()
    model.fit(pd.DataFrame(index=y.index), y)
    assert model.predict(pd.DataFrame(index=_quarters(3))).mean == pytest.approx(2.0)


def test_ridge_loo_matches_brute_force_leave_one_out():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(18, 4))
    X = (X - X.mean(0)) / X.std(0)
    y = X @ np.array([1.0, 0.0, -0.5, 0.2]) + rng.normal(size=18)
    _, _, chosen = ridge_loo_fit(X, y)

    def brute(penalty):
        total = 0.0
        for i in range(len(y)):
            keep = np.arange(len(y)) != i
            mean = y[keep].mean()
            xk = X[keep] - X[keep].mean(0)
            beta = np.linalg.solve(
                xk.T @ xk + penalty * np.eye(4), xk.T @ (y[keep] - mean)
            )
            total += (y[i] - mean - (X[i] - X[keep].mean(0)) @ beta) ** 2
        return total

    grid = [m * 4 for m in (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0)]
    assert chosen == pytest.approx(min(grid, key=brute))


def test_ridge_bridge_uses_the_bridge_rule_for_the_target_row():
    rng = np.random.default_rng(5)
    index = _quarters(31)
    X = pd.DataFrame(rng.normal(size=(31, 3)), index=index, columns=list("abc"))
    y = (2.0 * X["a"] + rng.normal(scale=0.1, size=31)).iloc[:30]
    model = RidgeBridgeNowcaster(min_obs=12)
    model.fit(X.iloc[:30], y)
    full = model.predict(X).mean
    ragged = X.copy()
    ragged.loc[index[-1], "a"] = np.nan
    persisted = X.copy()
    persisted.loc[index[-1], "a"] = X.loc[index[-2], "a"]
    assert model.predict(ragged).mean == pytest.approx(model.predict(persisted).mean)
    assert np.isfinite(full)
    assert len(model._y) == 30


def test_ar_fill_returns_nan_for_short_histories():
    fill = ARFill()
    rng = np.random.default_rng(0)
    paths = fill.forecast_paths([rng.normal(size=20), rng.normal(size=80)], 2)
    assert np.isnan(paths[0]).all() and np.isfinite(paths[1]).all()


def test_pooled_bridge_recovers_a_common_slope_and_country_scale():
    rng = np.random.default_rng(11)
    index = _quarters(21)
    panels, targets = ({}, {})
    for k, country in enumerate(["A", "B", "C"]):
        x = pd.Series(rng.normal(size=21), index=index)
        scale, level = (1.0 + k, 2.0 * k)
        y = level + scale * 0.8 * (x - x.iloc[:20].mean()) / x.iloc[:20].std(ddof=0)
        panels[country] = pd.DataFrame({"x": x})
        targets[country] = y.iloc[:20]
    out = pooled_bridge_nowcasts(panels, targets, ["A", "C"], min_obs=12)
    for country, k in (("A", 0), ("C", 2)):
        x = panels[country]["x"]
        truth = 2.0 * k + (1.0 + k) * 0.8 * (
            (x.iloc[-1] - x.iloc[:20].mean()) / x.iloc[:20].std(ddof=0)
        )
        assert out[country] == pytest.approx(truth, abs=1e-06)


def test_failure_rule_replaces_only_failures_with_real_time_values():
    from src.experiments.phase2_eval import apply_failure_rule

    quarters = _quarters(8)
    target = pd.Series([1.0, -2.0, 3.0, 1.0, 2.0, 1.0, 0.5, 9.0], index=quarters)
    releases = pd.Series(quarters + pd.DateOffset(months=6), index=quarters)
    q = quarters[6]
    dates = pd.date_range(q, periods=4, freq="MS")
    preds = pd.DataFrame(
        {
            "nowcast_date": list(dates) * 2,
            "target_quarter": q,
            "yhat": [1.0, 100000000.0, np.nan, 2.0, np.nan, 25.0, 31.0, 1.0],
            "model": ["a"] * 4 + ["b"] * 4,
            "variant": "",
        }
    )
    out = apply_failure_rule(
        preds, target, releases, window=4, train_start=pd.Timestamp("1990-01-01")
    )
    a = out[out.label == "a"].sort_values("nowcast_date")
    b = out[out.label == "b"].sort_values("nowcast_date")
    assert list(a["replaced"]) == [False, True, True, False]
    assert list(a["yhat"]) == [1.0, 1.0, 1.0, 2.0]
    assert list(b["replaced"]) == [True, False, True, False]
    assert b["yhat"].iloc[0] == pytest.approx(np.mean([3.0, 1.0, 2.0]))
    assert b["yhat"].iloc[2] == 25.0
    assert not out["yhat"].eq(9.0).any()


def test_dose_figure_renders_from_country_rmse(tmp_path):
    from src.experiments.figure_dose import STRATEGY_MODELS, figure_dose_response

    rows = []
    for country in ["A", "B", "C"]:
        for regime in ["w12", "w20", "w40", "w60", "expanding"]:
            for model in [
                "bridge",
                "dfm",
                "mean",
                *[m for ms in STRATEGY_MODELS.values() for m in ms],
            ]:
                rows.append(
                    {
                        "country": country,
                        "regime": regime,
                        "episode": "normal",
                        "model": model,
                        "n": 10,
                        "rmse": 1.0 + 0.1 * len(model) % 3,
                    }
                )
    source = tmp_path / "country_rmse.csv"
    pd.DataFrame(rows).to_csv(source, index=False)
    figure_dose_response(source, tmp_path)
    assert (tmp_path / "F6_dose_response.pdf").exists()
    data = pd.read_csv(tmp_path / "F6_data_dose_response.csv")
    assert set(data["comparator"]) == {"bridge", "dfm", "mean"}
