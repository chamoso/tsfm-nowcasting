from __future__ import annotations
import numpy as np
import pandas as pd
import pytest


def test_ar_benchmark_recovers_a_noiseless_autoregression():
    from src.eval.component import ar_forecast

    y = [1.0]
    for _ in range(200):
        y.append(0.5 + 0.8 * y[-1])
    path = ar_forecast(np.asarray(y), horizon=3)
    expected, last = ([], y[-1])
    for _ in range(3):
        last = 0.5 + 0.8 * last
        expected.append(last)
    np.testing.assert_allclose(path, expected, rtol=1e-06)
    assert np.isnan(ar_forecast(np.arange(10.0), horizon=2)).all()


def test_first_release_is_the_value_first_published_not_the_revised_one():
    from src.eval.component import first_releases

    months = pd.date_range("2020-01-01", periods=4, freq="MS")
    v1 = pd.Series([100.0, 101.0, np.nan, np.nan], index=months)
    v2 = pd.Series([100.0, 105.0, 106.0, np.nan], index=months)
    matrix = pd.DataFrame(
        {pd.Timestamp("2020-03-05"): v1, pd.Timestamp("2020-04-05"): v2}
    )
    spec = {"series": [{"fred_id": "X", "tcode": 5, "freq": "M"}]}
    first = first_releases(matrix, "X", spec)
    assert first[pd.Timestamp("2020-02-01")] == pytest.approx(np.log(101 / 100))
    assert first[pd.Timestamp("2020-03-01")] == pytest.approx(np.log(106 / 105))


def test_tasks_are_exactly_the_months_masked_blocks_fills():
    from src.eval.component import forecast_rows, ragged_tasks
    from src.experiments.run_backtest import _complete_ragged_panel

    index = pd.date_range("2016-01-01", "2019-02-01", freq="MS")
    rng = np.random.default_rng(0)
    panel = pd.DataFrame(
        rng.normal(size=(len(index), 3)), index=index, columns=list("abc")
    )
    panel.loc["2019-02-01", "a"] = np.nan
    panel.loc["2018-12-01":, "b"] = np.nan
    target = pd.Timestamp("2019-01-01")

    class _Stub:

        def forecast_paths(self, histories, horizon):
            return np.array(
                [[h[-1] + k + 1 for k in range(horizon)] for h in histories]
            )

    stub = _Stub()
    filled = _complete_ragged_panel(stub, panel, target)
    tasks = ragged_tasks(panel, target)
    paths = [stub.forecast_paths([t["history"]], t["horizon"])[0] for t in tasks]
    rows = pd.DataFrame(forecast_rows(tasks, "stub", paths))
    for r in rows.itertuples():
        assert filled.loc[r.month, r.series] == pytest.approx(r.forecast)
    months = pd.date_range(target, periods=3, freq="MS")
    was_missing = panel.reindex(months).isna()
    n_filled = int(was_missing.sum().sum())
    assert len(rows) == n_filled


def test_component_test_detects_a_uniformly_better_model():
    from src.eval.component import component_tests

    rng = np.random.default_rng(1)
    rows = []
    quarters = pd.date_range("2005-01-01", periods=40, freq="QS")
    for q in quarters:
        for s in ("x", "y"):
            e = rng.normal()
            scale = 1.0 if s == "x" else 10.0
            for model, factor in (("ar", 1.0), ("tsfm", 0.5)):
                rows.append(
                    {
                        "nowcast_date": q + pd.Timedelta(days=30),
                        "target_quarter": q,
                        "series": s,
                        "month": q,
                        "model": model,
                        "error": scale * factor * e,
                    }
                )
    table = component_tests(pd.DataFrame(rows)).set_index("model")
    assert table.loc["tsfm", "relative_mse"] == pytest.approx(0.25, rel=0.3)
    assert table.loc["tsfm", "finding"] == "model better"
