from __future__ import annotations
import json
import numpy as np
import pandas as pd
import pytest
from src.data.transforms import apply_tcode, transform_panel


def test_tcode_identities():
    x = pd.Series([1.0, 2.0, 4.0, 8.0])
    pd.testing.assert_series_equal(apply_tcode(x, 1), x)
    expected_2 = pd.Series([np.nan, 1.0, 2.0, 4.0])
    pd.testing.assert_series_equal(apply_tcode(x, 2), expected_2)
    expected_3 = expected_2.diff()
    pd.testing.assert_series_equal(apply_tcode(x, 3), expected_3)
    log2 = np.log(2.0)
    expected_5 = pd.Series([np.nan, log2, log2, log2])
    pd.testing.assert_series_equal(apply_tcode(x, 5), expected_5)
    expected_4 = np.log(x)
    pd.testing.assert_series_equal(apply_tcode(x, 4), expected_4)
    expected_6 = expected_5.diff()
    pd.testing.assert_series_equal(apply_tcode(x, 6), expected_6)
    with pytest.raises(ValueError):
        apply_tcode(x, 99)


def test_log_guard_nonpositive():
    x = pd.Series([1.0, -2.0, 0.0, 8.0])
    out4 = apply_tcode(x, 4)
    assert out4.isna().sum() == 2
    assert np.isnan(out4.iloc[1]) and np.isnan(out4.iloc[2])
    assert out4.iloc[0] == 0.0
    out5 = apply_tcode(x, 5)
    assert out5.isna().sum() >= 2


def test_transform_panel_applies_each_column():
    df = pd.DataFrame({"A": [1.0, 2.0, 4.0], "B": [10.0, 20.0, 30.0]})
    spec = {"series": [{"fred_id": "A", "tcode": 2}, {"fred_id": "B", "tcode": 1}]}
    out = transform_panel(df, spec)
    pd.testing.assert_series_equal(out["A"], apply_tcode(df["A"], 2))
    pd.testing.assert_series_equal(out["B"], apply_tcode(df["B"], 1))


def test_transform_panel_missing_tcode_raises():
    df = pd.DataFrame({"A": [1.0, 2.0]})
    spec = {"series": []}
    with pytest.raises(KeyError):
        transform_panel(df, spec)


def test_target_is_second_release(tmp_path):
    from src.data import alfred_client as ac
    from src.data.info_set import second_release_target

    series_id = "GDPC1"
    cache_dir = tmp_path / "fred"
    vintages = {
        "2010-04-29": [{"date": "2010-01-01", "value": "100.0"}],
        "2010-05-27": [{"date": "2010-01-01", "value": "101.0"}],
        "2010-06-25": [{"date": "2010-01-01", "value": "101.5"}],
        "2010-07-30": [
            {"date": "2010-01-01", "value": "101.5"},
            {"date": "2010-04-01", "value": "103.0"},
        ],
        "2010-08-27": [
            {"date": "2010-01-01", "value": "101.5"},
            {"date": "2010-04-01", "value": "104.0"},
        ],
    }
    key = ac._cache_key("vintagedates", series_id)
    (cache_dir / "vintagedates").mkdir(parents=True)
    (cache_dir / "vintagedates" / f"{key}.json").write_text(
        json.dumps({"vintage_dates": list(vintages.keys())})
    )
    for vintage_date_str, obs in vintages.items():
        obs_key = ac._cache_key(series_id, vintage_date_str)
        (cache_dir / "observations").mkdir(parents=True, exist_ok=True)
        (cache_dir / "observations" / f"{obs_key}.json").write_text(
            json.dumps({"observations": obs})
        )
    growth = second_release_target(
        series_id, cache_dir=cache_dir, output_dir=tmp_path / "processed"
    )
    expected_q2 = 400 * np.log(104.0 / 101.5)
    assert growth[pd.Timestamp("2010-04-01")] == pytest.approx(expected_q2)
    frame = pd.read_csv(
        tmp_path / "processed" / "target_second_release.csv",
        index_col="obs_date",
        parse_dates=["obs_date", "second_release_vintage"],
    )
    assert frame.loc[
        pd.Timestamp("2010-04-01"), "second_release_vintage"
    ] == pd.Timestamp("2010-08-27")
    assert frame.loc[pd.Timestamp("2010-04-01"), "gdp_level_second_release"] == 104.0
    matrix = ac.get_series_at_vintage(
        series_id, pd.Timestamp("2010-05-27").date(), cache_dir=cache_dir
    )
    assert matrix.loc[pd.Timestamp("2010-01-01")] == 101.0
