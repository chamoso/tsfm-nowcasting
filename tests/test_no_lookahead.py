from __future__ import annotations
import copy
import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from src.data import alfred_client
from src.data.info_set import information_set


def _write_vintagedates(cache_dir, series_id, vintage_date_strs):
    key = alfred_client._cache_key("vintagedates", series_id)
    path = alfred_client._cache_path(cache_dir, "vintagedates", key)
    path.write_text(json.dumps({"vintage_dates": vintage_date_strs}))


def _write_observations(cache_dir, series_id, vintage_date_str, obs):
    key = alfred_client._cache_key(series_id, vintage_date_str)
    path = alfred_client._cache_path(cache_dir, "observations", key)
    path.write_text(json.dumps({"observations": obs}))


def _toy_vintages(cache_dir) -> dict[str, list[str]]:
    series_id = "IND"
    vintages = {
        "2020-01-15": [{"date": "2019-12-01", "value": "100.0"}],
        "2020-02-15": [
            {"date": "2019-12-01", "value": "101.0"},
            {"date": "2020-01-01", "value": "105.0"},
        ],
        "2020-03-15": [
            {"date": "2019-12-01", "value": "101.0"},
            {"date": "2020-01-01", "value": "106.0"},
            {"date": "2020-02-01", "value": "110.0"},
        ],
    }
    _write_vintagedates(cache_dir, series_id, list(vintages.keys()))
    for vintage_date_str, obs in vintages.items():
        _write_observations(cache_dir, series_id, vintage_date_str, obs)
    return {series_id: vintages}


def test_information_set_ignores_future_vintages(tmp_path):
    cache_dir = tmp_path / "fred"
    vintages = _toy_vintages(cache_dir)
    series_id = next(iter(vintages))
    t = pd.Timestamp("2020-02-20").date()
    before = information_set(t, [series_id], cache_dir=cache_dir)
    future_obs = copy.deepcopy(vintages[series_id]["2020-03-15"])
    for row in future_obs:
        row["value"] = "-999.0"
    _write_observations(cache_dir, series_id, "2020-03-15", future_obs)
    after = information_set(t, [series_id], cache_dir=cache_dir)
    pd.testing.assert_frame_equal(before, after)
    assert -999.0 not in after[series_id].values
    assert after.loc["2020-01-01", series_id] == 105.0
    assert pd.isna(after.loc["2020-02-01", series_id])


def test_backward_impute_never_uses_future():
    from src.models.ml_baselines import backward_impute

    rng = np.random.default_rng(0)
    index = pd.date_range("2000-01-01", periods=40, freq="MS")
    frame = pd.DataFrame(rng.normal(size=(40, 3)), index=index, columns=list("abc"))
    frame.iloc[5:8, 0] = np.nan
    frame.iloc[20:24, 1] = np.nan
    k = 25
    for method in ("locf", "expanding_mean"):
        before = backward_impute(frame, method=method)
        shuffled = frame.copy()
        tail = shuffled.iloc[k + 1 :].to_numpy()
        rng.shuffle(tail)
        shuffled.iloc[k + 1 :] = tail * 7.5 - 100.0
        after = backward_impute(shuffled, method=method)
        pd.testing.assert_frame_equal(before.iloc[: k + 1], after.iloc[: k + 1])


def test_ragged_mask_only_removes_information():
    from src.data.features import apply_ragged_mask, ragged_mask

    index = pd.date_range("2000-01-01", periods=24, freq="MS")
    frame = pd.DataFrame(
        np.arange(24 * 2, dtype=float).reshape(24, 2), index=index, columns=["a", "b"]
    )
    target_quarter = pd.Timestamp("2001-10-01")
    frame.loc[pd.Timestamp("2001-11-01") :, "a"] = np.nan
    frame.loc[pd.Timestamp("2001-12-01"), "b"] = np.nan
    masked = apply_ragged_mask(frame, ragged_mask(frame, target_quarter))
    assert masked.isna().sum().sum() >= frame.isna().sum().sum()
    kept = masked.notna()
    pd.testing.assert_frame_equal(masked[kept], frame[kept])


def test_quarterly_covariates_replicate_the_target_quarter_edge():
    from src.data.features import quarterly_covariates

    index = pd.date_range("2000-01-01", "2002-01-01", freq="MS")
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(
        {"a": rng.normal(size=len(index)), "b": rng.normal(size=len(index))},
        index=index,
    )
    frame = frame.reindex(pd.date_range("2000-01-01", "2002-02-01", freq="MS"))
    frame.loc["2002-02-01", "b"] = 0.25
    target_quarter = pd.Timestamp("2002-01-01")
    covariates = quarterly_covariates(frame, target_quarter)
    assert covariates.index[-1] == target_quarter
    quarter = pd.Timestamp("2001-04-01")
    m1, m2 = (quarter, quarter + pd.DateOffset(months=1))
    assert covariates.loc[quarter, "a"] == pytest.approx(frame.loc[m1, "a"])
    assert covariates.loc[quarter, "b"] == pytest.approx(
        (frame.loc[m1, "b"] + 2 * frame.loc[m2, "b"]) / 3
    )
    scrambled = frame.copy()
    position = (scrambled.index.month - 1) % 3
    past = scrambled.index < target_quarter
    scrambled.loc[past & (position >= 1), "a"] = 1000000.0
    scrambled.loc[past & (position == 2), "b"] = -1000000.0
    pd.testing.assert_frame_equal(
        quarterly_covariates(scrambled, target_quarter), covariates
    )


def test_quarterly_covariates_drop_series_without_variation():
    from src.data.features import quarterly_covariates

    index = pd.date_range("2000-01-01", "2001-12-01", freq="MS")
    frame = pd.DataFrame(
        {"live": np.arange(len(index), dtype=float), "once": np.nan, "never": np.nan},
        index=index,
    )
    frame.loc[index[0], "once"] = 3.0
    covariates = quarterly_covariates(frame, pd.Timestamp("2001-10-01"))
    assert list(covariates.columns) == ["live"]


def test_model_pipeline_no_leakage(tmp_path):
    from src.data import features
    from src.data.info_set import vintage_matrix

    cache_dir = tmp_path / "fred"
    vintages = _toy_vintages(cache_dir)
    series_id = next(iter(vintages))
    spec = {"series": [{"fred_id": series_id, "tcode": 1, "freq": "M"}]}
    t = pd.Timestamp("2020-02-20")

    def stub_nowcast(cache):
        matrices = {series_id: vintage_matrix(series_id, cache_dir=cache)}
        panel = features.monthly_panel_at(t.date(), matrices, spec)
        return float(features.quarterly_aggregate(panel).iloc[-1, 0])

    before = stub_nowcast(cache_dir)
    future = copy.deepcopy(vintages[series_id]["2020-03-15"])
    for row in future:
        row["value"] = "-999.0"
    _write_observations(cache_dir, series_id, "2020-03-15", future)
    for stale in Path("data/processed/vintage_matrices").glob(f"{series_id}_*.parquet"):
        stale.unlink()
    assert stub_nowcast(cache_dir) == before


def test_second_release_target_differences_within_one_vintage(tmp_path):
    from src.data.info_set import second_release_target

    cache_dir = tmp_path / "fred"
    series_id = "GDP_TEST"
    vintages = {
        "2020-04-30": [
            {"date": "2019-10-01", "value": "100.0"},
            {"date": "2020-01-01", "value": "101.0"},
        ],
        "2020-05-28": [
            {"date": "2019-10-01", "value": "100.0"},
            {"date": "2020-01-01", "value": "101.2"},
        ],
        "2020-07-30": [
            {"date": "2019-10-01", "value": "150.0"},
            {"date": "2020-01-01", "value": "151.8"},
            {"date": "2020-04-01", "value": "144.0"},
        ],
        "2020-08-27": [
            {"date": "2019-10-01", "value": "150.0"},
            {"date": "2020-01-01", "value": "151.8"},
            {"date": "2020-04-01", "value": "144.3"},
        ],
    }
    _write_vintagedates(cache_dir, series_id, list(vintages))
    for vintage_date, observations in vintages.items():
        _write_observations(cache_dir, series_id, vintage_date, observations)
    growth = second_release_target(
        series_id, cache_dir=cache_dir, output_dir=tmp_path / "processed"
    )
    expected = 400 * np.log(144.3 / 151.8)
    assert growth.loc[pd.Timestamp("2020-04-01")] == pytest.approx(expected)
    assert abs(growth.loc[pd.Timestamp("2020-04-01")]) < 30


def test_sahm_signal_reads_only_the_vintage_published_by_each_date():
    from src.models.switching import sahm_indicator, sahm_signal

    months = pd.date_range("2018-01-01", periods=24, freq="MS")
    early = pd.Series(4.0, index=months)
    late = early.copy()
    late.iloc[-3:] = [5.0, 6.0, 7.0]
    matrix = pd.DataFrame(
        {pd.Timestamp("2020-01-10"): early, pd.Timestamp("2020-03-10"): late}
    )
    signal = sahm_signal(
        [pd.Timestamp("2020-02-01"), pd.Timestamp("2020-04-01")], matrix
    ).set_index("nowcast_date")
    assert not signal.loc["2020-02-01", "stress"]
    assert signal.loc["2020-04-01", "stress"]
    assert sahm_indicator(late) == pytest.approx(6.0 - 4.0)


def test_rolling_window_starts_w_quarters_before_the_target():
    from src.experiments.run_backtest import _window_start

    target = pd.Timestamp("2010-01-01")
    assert _window_start(target, 20, "1990-01-01") == pd.Timestamp("2005-01-01")
    assert _window_start(target, None, "1990-01-01") == pd.Timestamp("1990-01-01")
    assert _window_start(target, 200, "1990-01-01") == pd.Timestamp("1990-01-01")


def test_hybrid_fill_writes_only_unpublished_target_quarter_cells():
    from src.experiments.run_backtest import _fill_target_quarter

    index = pd.date_range("2018-06-01", "2019-02-01", freq="MS")
    panel = pd.DataFrame({"x": np.arange(len(index), dtype=float)}, index=index)
    panel.loc["2019-02-01", "x"] = np.nan
    forecasts = pd.DataFrame(
        {
            "series": ["x"] * 4,
            "month": pd.to_datetime(
                ["2018-12-01", "2019-01-01", "2019-02-01", "2019-03-01"]
            ),
            "forecast": [-1.0, -2.0, -3.0, -4.0],
        }
    )
    filled = _fill_target_quarter(panel, pd.Timestamp("2019-01-01"), forecasts)
    assert filled.loc["2018-12-01", "x"] == panel.loc["2018-12-01", "x"]
    assert filled.loc["2019-01-01", "x"] == panel.loc["2019-01-01", "x"]
    assert (
        filled.loc["2019-02-01", "x"] == -3.0 and filled.loc["2019-03-01", "x"] == -4.0
    )
