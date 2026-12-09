import numpy as np
import pandas as pd
from src.experiments import posthoc_review as post
from src.models.short_sample import FILL_REGISTRY, HistoricalMeanFill, LastValueFill


def test_naive_fills_use_only_the_history_given():
    history = [np.array([1.0, 2.0, np.nan, 6.0]), np.arange(20.0)]
    last = LastValueFill().forecast_paths(history, 3)
    assert np.allclose(last[0], 6.0) and np.allclose(last[1], 19.0)
    mean = HistoricalMeanFill(min_obs=12).forecast_paths(history, 2)
    assert np.isnan(mean[0]).all()
    assert np.allclose(mean[1], 9.5)
    assert {"ar", "last", "histmean"} <= set(FILL_REGISTRY)


def test_block_indices_are_contiguous_blocks_inside_the_sample():
    rng = np.random.default_rng(0)
    index = post.block_indices(n=30, block=4, reps=50, rng=rng)
    assert index.shape == (50, 30)
    assert index.min() >= 0 and index.max() < 30
    steps = np.diff(index[:, :4], axis=1)
    assert (steps == 1).all()


def test_effect_recovers_a_known_ratio_and_brackets_it():
    rng = np.random.default_rng(1)
    b = rng.uniform(0.5, 1.5, size=80)
    series = pd.DataFrame({"a": 1.2 * b, "b": b})
    cfg = {
        "hac_lags_sensitivity": [0, 4],
        "bootstrap": {"replications": 499, "block_quarters": 4},
        "ci_levels": [0.9],
        "power": {"alpha": 0.1, "power": 0.8},
    }
    row = post.effect(series, cfg, lags=4, rng=rng)
    assert np.isclose(row["ratio"], 1.2)
    assert row["ci90_low"] <= 1.2 <= row["ci90_high"]
    assert row["p_value"] < 0.01 and row["dm_stat"] > 0


def test_decomposition_identity_is_exact():
    rng = np.random.default_rng(2)
    index = pd.MultiIndex.from_product(
        [
            pd.date_range("2010-01-01", periods=3, freq="MS"),
            [pd.Timestamp("2010-01-01")],
        ],
        names=["nowcast_date", "target_quarter"],
    )
    table = pd.DataFrame(
        rng.normal(size=(3, 2)), index=index, columns=["bridge", "mean"]
    )
    episode = pd.Series("normal", index=index)
    cfg = {"ar_completed": "ar:masked_blocks", "completed": [], "univariate": []}
    out = post.decomposition(cfg, {"w20": {"AAA": (table, episode)}}, {"AAA": 2.0})
    row = out.iloc[0]
    assert np.isclose(
        row["mse_gap_to_mean"], row["added_variance"] - row["captured_signal"]
    )
