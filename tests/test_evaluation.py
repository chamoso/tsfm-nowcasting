from __future__ import annotations
import numpy as np
import pandas as pd
import pytest
from src.eval import metrics

QUARTERS = pd.date_range("2010-01-01", periods=16, freq="QS")
DATES = QUARTERS + pd.Timedelta(days=45)
TARGET = pd.Series(np.linspace(-4.0, 4.0, len(QUARTERS)), index=QUARTERS)


def _rows(model: str, variant: str, errors) -> list[dict]:
    return [
        {
            "nowcast_date": d,
            "target_quarter": q,
            "yhat": TARGET.loc[q] + e,
            "model": model,
            "variant": variant,
            "run_id": "t",
        }
        for d, q, e in zip(DATES, QUARTERS, errors)
    ]


def test_comparison_set_drops_ablations_and_extra_seeds_only():
    frame = pd.DataFrame(
        _rows("dfm", "", np.zeros(16))
        + _rows("dfm_balanced_panel", "", np.zeros(16))
        + _rows("dfm_final_vintage", "", np.zeros(16))
        + _rows("xgboost", "", np.zeros(16))
        + _rows("xgboost", "seed43", np.zeros(16))
        + _rows("chronos", "masked_blocks", np.zeros(16))
    )
    kept = metrics.comparison_set(frame)
    labels = set(zip(kept["model"], kept["variant"]))
    assert labels == {("dfm", ""), ("xgboost", ""), ("chronos", "masked_blocks")}


def test_ablation_decomposition_adds_up_and_has_the_right_signs():
    real = np.full(16, 2.0)
    revised = np.full(16, 1.5)
    balanced = np.full(16, 1.8)
    frame = pd.DataFrame(
        _rows("bridge", "", real)
        + _rows("bridge_final_vintage", "", revised)
        + _rows("bridge_balanced_panel", "", balanced)
    )
    table = metrics.ablation_decomposition(frame, TARGET).set_index("model")
    row = table.loc["bridge"]
    assert row["revisions_pct"] == pytest.approx(25.0)
    assert row["ragged_edge_pct"] == pytest.approx(-15.0)
    assert row["total_pct"] == pytest.approx(10.0)
    assert row["revisions_pct"] + row["ragged_edge_pct"] == pytest.approx(
        row["total_pct"]
    )


def test_ablation_decomposition_pairs_variants_with_their_own_twins():
    frame = pd.DataFrame(
        _rows("chronos", "masked_blocks", np.full(16, 2.0))
        + _rows("chronos_final_vintage", "masked_blocks", np.full(16, 2.0))
        + _rows("chronos_balanced_panel", "masked_blocks", np.full(16, 1.0))
        + _rows("chronos", "aggregate_q", np.full(16, 3.0))
    )
    table = metrics.ablation_decomposition(frame, TARGET)
    assert list(table["model"]) == ["chronos:masked_blocks"]
    assert table["ragged_edge_pct"].iloc[0] == pytest.approx(50.0)


def test_seed_sensitivity_summarises_the_base_run_and_its_replicates():
    frame = pd.DataFrame(
        _rows("xgboost", "", np.full(16, 1.0))
        + _rows("xgboost", "seed43", np.full(16, 2.0))
        + _rows("xgboost", "seed44", np.full(16, 3.0))
        + _rows("dfm", "", np.full(16, 9.0))
    )
    table = metrics.seed_sensitivity(frame, TARGET).set_index("model")
    assert list(table.index) == ["xgboost"]
    row = table.loc["xgboost"]
    assert row["n_seeds"] == 3
    assert row["rmse_mean"] == pytest.approx(2.0)
    assert row["rmse_min"] == pytest.approx(1.0)
    assert row["rmse_max"] == pytest.approx(3.0)
    assert row["rmse_sd"] == pytest.approx(1.0)


def test_error_table_reports_the_non_crisis_complement():
    errors = np.where(np.arange(16) < 4, 20.0, 0.5)
    frame = pd.DataFrame(_rows("dfm", "", errors))
    episode = (
        QUARTERS[0].to_period("Q").strftime("%YQ%q"),
        QUARTERS[3].to_period("Q").strftime("%YQ%q"),
    )
    table = metrics.error_table(frame, TARGET, episodes={"crisis": episode})
    cells = table[table["block"] == "all"].set_index("episode")["rmse"]
    assert {"full", "crisis", "normal"} <= set(cells.index)
    assert cells["normal"] == pytest.approx(0.5)
    assert cells["crisis"] == pytest.approx(20.0)


def _nyfed(dates, quarters, values, source="realtime_v1") -> pd.DataFrame:
    return pd.DataFrame(
        {"date": dates, "target_quarter": quarters, "nowcast": values, "source": source}
    )


def test_nyfed_comparison_without_the_series_reports_nan_and_says_why():
    frame = pd.DataFrame(_rows("dfm", "", np.zeros(16)))
    out = metrics.nyfed_comparison(frame, nyfed=None)
    assert len(out) == 16
    assert out["nyfed_nowcast"].isna().all()
    assert out["note"].str.contains("make data-nyfed").all()


def test_nyfed_comparison_never_aligns_to_a_later_fed_release():
    frame = pd.DataFrame(_rows("dfm", "", np.zeros(16)))
    later = _nyfed(
        frame["nowcast_date"] + pd.Timedelta(days=1),
        frame["target_quarter"],
        np.arange(16, dtype=float),
    )
    out = metrics.nyfed_comparison(frame, nyfed=later)
    assert out["nyfed_nowcast"].isna().all(), "aligned to a release after the nowcast"


def test_nyfed_comparison_never_pairs_two_different_quarters():
    frame = pd.DataFrame(_rows("dfm", "", np.zeros(16)))
    same_day_next_quarter = _nyfed(
        frame["nowcast_date"],
        frame["target_quarter"] + pd.offsets.QuarterBegin(startingMonth=1),
        np.full(16, 99.0),
    )
    out = metrics.nyfed_comparison(frame, nyfed=same_day_next_quarter)
    assert out["nyfed_nowcast"].isna().all(), "paired a different target quarter"


def test_nyfed_comparison_computes_rho_per_source():
    frame = pd.DataFrame(_rows("dfm", "", np.linspace(-1, 1, 16)))
    matched = _nyfed(
        frame["nowcast_date"], frame["target_quarter"], frame["yhat"] * 2 + 1
    )
    comparison = metrics.nyfed_comparison(frame, nyfed=matched, target=TARGET)
    summary = metrics.nyfed_summary(comparison).set_index("source")
    assert comparison["nyfed_nowcast"].notna().sum() == 16
    assert summary.loc["realtime_v1", "rho"] == pytest.approx(1.0)
    assert bool(summary.loc["realtime_v1", "is_m1_test"])
    assert bool(summary.loc["realtime_v1", "meets_threshold"])


def test_calm_attribution_credits_the_bridge_not_the_tsfm():
    from src.experiments.outputs import _calm_attribution

    calm = pd.DataFrame(
        {
            "model": ["dfm", "bridge", "chronos:masked_blocks", "chronos:aggregate_q"],
            "rmse": [1.7, 1.5, 1.47, 1.62],
        }
    )
    text = _calm_attribution(calm, calm_dfm=1.7)
    assert "bridge equations alone reach 1.500" in text
    assert "chronos +2.0%" in text
    assert "chronos:aggregate_q" in text


def test_finetune_curve_parses_rate_suffixed_variants():
    from src.experiments.outputs import finetune_curve

    rows = []
    for variant, err in [
        ("lora_ft_steps0", 1.0),
        ("lora_ft_steps50_lr1e-05", 2.0),
        ("lora_ft_steps50_lr0.001", 3.0),
    ]:
        rows += _rows("chronos", variant, np.full(16, err))
    scored = metrics.attach_errors(pd.DataFrame(rows), TARGET)
    curve = finetune_curve(scored)
    assert set(curve["lr"]) == {1e-05, 0.001}
    for rate in (1e-05, 0.001):
        path = curve[curve["lr"] == rate].sort_values("steps")
        assert list(path["steps"]) == [
            0,
            50,
        ], "curve must start at the pretrained point"
        assert path["rmse"].iloc[0] == pytest.approx(1.0)


def test_each_finetuning_mode_starts_from_its_own_pretrained_point(tmp_path):
    import matplotlib

    matplotlib.use("Agg")
    from src.experiments.outputs import figure_f3_budget

    rows = _rows("dfm", "", np.full(16, 0.5))
    for variant, err in [
        ("lora_ft_steps0", 1.0),
        ("lora_ft_steps50_lr1e-05", 2.0),
        ("lora_ft_steps50_lr0.001", 3.0),
        ("lora_panel_steps0", 4.0),
        ("lora_panel_steps50_lr1e-05", 5.0),
        ("lora_panel_steps50_lr0.001", 6.0),
    ]:
        rows += _rows("chronos", variant, np.full(16, err))
    curve = figure_f3_budget(pd.DataFrame(rows), TARGET, _calendar(), tmp_path)
    assert set(curve["mode"]) == {"lora_ft", "lora_panel"}
    for mode, start in [("lora_ft", 1.0), ("lora_panel", 4.0)]:
        zero = curve[(curve["mode"] == mode) & (curve["steps"] == 0)]
        assert zero["rmse"].to_numpy() == pytest.approx([start, start])
    assert (tmp_path / "F3_finetune_budget.pdf").exists()


def test_finetune_curve_rejects_names_it_cannot_parse():
    from src.experiments.outputs import finetune_curve

    scored = metrics.attach_errors(
        pd.DataFrame(_rows("chronos", "lora_ft_stepsXX", np.zeros(16))), TARGET
    )
    with pytest.raises(ValueError, match="Unparseable"):
        finetune_curve(scored)


def test_ablation_decomposition_by_episode_does_not_cancel_opposite_effects():
    crisis = np.arange(16) < 4
    dfm_rev = np.where(crisis, 10.0, 1.0)
    dfm_bal = np.where(crisis, 5.0, 1.0)
    brd_rev = np.where(crisis, 5.0, 1.0)
    brd_bal = np.where(crisis, 10.0, 1.0)
    frame = pd.DataFrame(
        _rows("dfm", "", dfm_rev)
        + _rows("dfm_final_vintage", "", dfm_rev)
        + _rows("dfm_balanced_panel", "", dfm_bal)
        + _rows("bridge", "", brd_rev)
        + _rows("bridge_final_vintage", "", brd_rev)
        + _rows("bridge_balanced_panel", "", brd_bal)
    )
    episode = (
        QUARTERS[0].to_period("Q").strftime("%YQ%q"),
        QUARTERS[3].to_period("Q").strftime("%YQ%q"),
    )
    table = metrics.ablation_decomposition(
        frame, TARGET, episodes={"crisis": episode}
    ).set_index(["episode", "model"])["ragged_edge_pct"]
    assert table["normal", "dfm"] == pytest.approx(0.0)
    assert table["normal", "bridge"] == pytest.approx(0.0)
    assert table["crisis", "dfm"] == pytest.approx(50.0)
    assert table["crisis", "bridge"] == pytest.approx(-100.0)


def test_comparison_set_keeps_finetune_variants_for_figure_f3():
    frame = pd.DataFrame(
        _rows("chronos", "lora_ft_steps50_lr0.001", np.zeros(16))
        + _rows("xgboost", "", np.full(16, 2.0))
        + _rows("xgboost", "seed45", np.full(16, 1.0))
    )
    kept = set(zip(*[metrics.comparison_set(frame)[c] for c in ("model", "variant")]))
    assert ("chronos", "lora_ft_steps50_lr0.001") in kept
    assert ("xgboost", "seed45") not in kept


def _release_after(days: int) -> pd.Series:
    return pd.Series(QUARTERS + pd.Timedelta(days=days), index=QUARTERS)


def test_past_errors_never_reveal_an_error_before_its_release():
    from src.eval.recursive import PastErrors, error_frame

    frame = pd.DataFrame(_rows("dfm", "", np.arange(16, dtype=float)))
    errors = error_frame(frame, TARGET, _release_after(150))
    history = PastErrors(errors, min_obs=1)
    for date, quarter in zip(DATES, QUARTERS):
        known = history.at(date)
        assert (known["known_from"] <= date).all()
        assert quarter not in set(known["target_quarter"])


def test_past_errors_prefer_the_same_horizon_when_the_record_allows():
    from src.eval.recursive import PastErrors

    frame = pd.DataFrame(
        {
            "label": ["m"] * 6,
            "nowcast_date": pd.date_range("2000-01-01", periods=6, freq="7D"),
            "target_quarter": pd.Timestamp("1999-01-01"),
            "yhat": 0.0,
            "error": [1.0, 1.0, 1.0, 9.0, 9.0, 9.0],
            "weeks_to_release": [1, 1, 1, 5, 5, 5],
            "known_from": pd.Timestamp("2000-01-01"),
        }
    )
    history = PastErrors(frame, min_obs=3)
    same = history.at(pd.Timestamp("2001-01-01"), horizon=1)
    assert set(same["weeks_to_release"]) == {1}
    history = PastErrors(frame, min_obs=4)
    assert len(history.at(pd.Timestamp("2001-01-01"), horizon=1)) == 6


def _calendar() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "nowcast_date": DATES,
            "target_quarter": QUARTERS,
            "release_date": DATES + pd.Timedelta(days=7),
        }
    )


def test_combination_rejects_pool_members_without_predictions():
    from src.models.combination import combine

    frame = pd.DataFrame(_rows("dfm", "", np.zeros(16)))
    with pytest.raises(KeyError, match="bridge"):
        combine(frame, TARGET, _release_after(150), _calendar(), pool=("dfm", "bridge"))


def test_combination_mean_and_median_are_exact_and_weights_use_only_the_past():
    from src.models.combination import combine

    frame = pd.DataFrame(
        _rows("a", "", np.full(16, 1.0)) + _rows("b", "", np.full(16, 3.0))
    )
    out = combine(
        frame, TARGET, _release_after(150), _calendar(), pool=("a", "b"), min_obs=2
    ).set_index(["variant", "nowcast_date"])["yhat"]
    truth = TARGET.to_numpy()
    np.testing.assert_allclose(out.loc["mean"].to_numpy(), truth + 2.0)
    np.testing.assert_allclose(out.loc["median"].to_numpy(), truth + 2.0)
    assert out.loc["invmse", DATES[0]] == pytest.approx(truth[0] + 2.0)
    assert out.loc["invmse", DATES[-1]] < truth[-1] + 2.0
    assert out.loc["best", DATES[-1]] == pytest.approx(truth[-1] + 1.0)


def test_pinball_loss_is_the_quantile_loss():
    from src.eval.density import pinball

    y = np.array([0.0, 0.0])
    q = np.array([1.0, -1.0])
    np.testing.assert_allclose(pinball(y, q, 0.9), [0.1, 0.9])
    np.testing.assert_allclose(pinball(y, q, 0.5), [0.5, 0.5])


def test_empirical_quantiles_use_only_errors_known_at_the_date():
    from src.eval.density import empirical_quantiles

    base = np.random.default_rng(1).normal(size=16)
    changed = base.copy()
    changed[5] = 500.0
    release = _release_after(150)

    def spread(errors: np.ndarray) -> np.ndarray:
        q = empirical_quantiles(
            pd.DataFrame(_rows("m", "", errors)), TARGET, release, _calendar(), 3
        ).sort_values("nowcast_date")
        return q["q90"].to_numpy() - (TARGET.to_numpy() + errors)

    before = np.asarray(DATES < release.loc[QUARTERS[5]])
    unchanged, moved = (spread(base), spread(changed))
    np.testing.assert_allclose(unchanged[before], moved[before])
    assert np.nanmax(np.abs(unchanged[~before] - moved[~before])) > 1.0


def _errors_table(cells: dict) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"episode": e, "block": "all", "model": m, "n": 10, "rmse": r}
            for (e, m), r in cells.items()
        ]
    )


def test_combination_summary_reports_every_rule_and_the_ex_post_best():
    from src.experiments.outputs import _combination_lines

    errors = _errors_table(
        {
            ("full", "dfm"): 3.0,
            ("full", "combo:mean"): 3.5,
            ("full", "combo:median"): 2.8,
            ("normal", "dfm"): 1.8,
            ("normal", "bridge"): 1.5,
            ("normal", "combo:mean"): 1.6,
            ("normal", "combo:median"): 1.4,
            ("covid", "dfm"): 8.0,
            ("covid", "combo:median"): 9.0,
        }
    )
    dm = pd.DataFrame({"block": ["all"], "model": ["combo:median"], "p_value": [0.04]})
    text = "\n".join(_combination_lines(errors, dm))
    assert "BEATS the DFM" in text and "1 of 2 rules" in text
    assert "mean 3.500" in text and "median 2.800" in text
    assert "best single pool member (bridge)" in text
    assert "COVID" in text


def test_combination_summary_without_combinations_says_so():
    from src.experiments.outputs import _combination_lines

    errors = _errors_table({("full", "dfm"): 3.0})
    assert "make combine" in "\n".join(_combination_lines(errors, pd.DataFrame()))


def test_covariate_summary_compares_each_model_with_itself():
    from src.experiments.outputs import _covariate_lines

    errors = _errors_table(
        {
            ("full", "dfm"): 3.0,
            ("full", "bridge"): 4.0,
            ("full", "chronos2:aggregate_q"): 5.0,
            ("full", "chronos2:covariates"): 4.5,
            ("full", "timesfm:aggregate_q"): 5.0,
            ("full", "timesfm:covariates"): 5.5,
            ("normal", "bridge"): 1.5,
            ("normal", "chronos2:covariates"): 1.4,
            ("normal", "timesfm:covariates"): 1.7,
        }
    )
    text = "\n".join(_covariate_lines(errors))
    assert "1 of 2 models" in text
    assert "(chronos2:covariates, 4.500) does not beat the DFM" in text
    assert "beats the plain bridge" in text


def test_density_summary_reports_rank_and_calibration():
    from src.experiments.outputs import _density_lines

    density = pd.DataFrame(
        [
            ("full", "dfm", "empirical", 100, 0.7, 0.78, 4.0),
            ("full", "bridge", "empirical", 100, 0.8, 0.7, 3.0),
            ("full", "chronos:aggregate_q", "empirical", 100, 0.9, 0.75, 5.0),
            ("full", "chronos:aggregate_q", "native", 100, 0.85, 0.79, 4.5),
        ],
        columns=["episode", "model", "source", "n", "pinball", "coverage80", "width80"],
    )
    text = "\n".join(_density_lines(density))
    assert "The DFM ranks 1 of 3" in text
    assert "1 of 1 TSFM variants" in text
    assert "chronos:aggregate_q (coverage 0.79" in text


def _early(rows: list[tuple[str, float]]) -> pd.DataFrame:
    return pd.DataFrame(
        [{"episode": "full", "block": "start", "model": m, "rmse": v} for m, v in rows]
    )


def test_h2_is_judged_at_early_horizons_as_stated():
    from src.experiments.outputs import _h2_early_lines

    supported = _early(
        [
            ("chronos:lora_ft_steps0", 3.5),
            ("chronos:lora_ft_steps50_lr0.001", 2.0),
            ("xgboost", 3.0),
        ]
    )
    text = " ".join(_h2_early_lines(supported))
    assert "**SUPPORTED at early horizons" in text and "1 of 1" in text


def test_h2_credits_the_strategy_when_the_pretrained_point_already_wins():
    from src.experiments.outputs import _h2_early_lines

    strategy_only = _early(
        [
            ("chronos:lora_panel_steps0", 1.0),
            ("chronos:lora_panel_steps50_lr0.001", 2.0),
            ("xgboost", 3.0),
        ]
    )
    text = " ".join(_h2_early_lines(strategy_only))
    assert "NOT SUPPORTED as a fine-tuning effect" in text
    assert "chronos lora_panel 1.000" in text


def test_efficiency_counts_only_runs_behind_the_live_predictions():
    manifests = [
        {"run_id": "smoke", "compute": {"chronos": {"n_calls": 5, "seconds": 1.0}}},
        {"run_id": "a", "compute": {"chronos": {"n_calls": 10, "seconds": 2.0}}},
        {"run_id": "b", "compute": {"chronos": {"n_calls": 30, "seconds": 4.0}}},
    ]
    preds = pd.DataFrame({"run_id": ["a", "b", "b"]})
    table = metrics.efficiency_table(manifests, preds).set_index("model")
    assert table.loc["chronos", "n_calls"] == 40
    assert table.loc["chronos", "runs"] == 2
    assert table.loc["chronos", "seconds_per_call"] == pytest.approx(6.0 / 40)


def test_international_summary_ranks_the_benchmark():
    from src.experiments.outputs import _international_lines

    t4 = _errors_table(
        {
            ("full", "dfm"): 21.0,
            ("full", "bridge"): 14.0,
            ("full", "chronos2:covariates"): 13.0,
            ("normal", "dfm"): 3.9,
            ("normal", "bridge"): 1.9,
        }
    )
    text = " ".join(_international_lines(t4))
    assert "chronos2:covariates (13.000)" in text
    assert "the DFM ranks 3 of 3" in text and "bridge (1.900), DFM 3.900" in text
    assert "make backtest-intl" in " ".join(_international_lines(None))


def test_dm_counts_one_observation_per_target_quarter():
    from src.eval.dm_test import dm_test

    rng = np.random.default_rng(8)
    e1, e2 = (rng.normal(size=80), rng.normal(size=80) * 1.3)
    quarters = np.arange(80)
    once = dm_test(e1, e2, hac_lags=4)[0]
    stacked = [np.repeat(x, 13) for x in (e1, e2, quarters)]
    clustered = dm_test(stacked[0], stacked[1], hac_lags=4, clusters=stacked[2])[0]
    naive = dm_test(stacked[0], stacked[1], hac_lags=4)[0]
    assert clustered == pytest.approx(once)
    assert abs(naive) > 1.3 * abs(once)


def test_holm_matches_the_reference_implementation():
    from statsmodels.stats.multitest import multipletests
    from src.eval.dm_test import holm

    p = np.array([0.01, 0.04, 0.03, 0.2, 0.004, 0.5])
    np.testing.assert_allclose(holm(p), multipletests(p, method="holm")[1])
    with_gap = holm(np.array([0.01, np.nan, 0.03]))
    assert np.isnan(with_gap[1])
    np.testing.assert_allclose(with_gap[[0, 2]], [0.02, 0.03])


def test_prespecified_tests_report_every_pair_with_its_direction():
    from src.eval.dm_test import prespecified_tests

    rng = np.random.default_rng(3)
    noise = rng.normal(size=16)
    rows = (
        _rows("good", "", 0.3 * noise)
        + _rows("bad", "", 2.0 * noise + rng.normal(size=16))
        + _rows("ref", "", noise)
    )
    families = {
        "F": {"models": ["good", "bad"], "against": ["ref"], "episodes": ["full"]}
    }
    table = prespecified_tests(pd.DataFrame(rows), TARGET, families, alpha=0.1)
    assert list(table["model"]) == ["good", "bad"]
    assert (table["n_quarters"] == 16).all()
    good = table.set_index("model").loc["good"]
    assert good["dm_stat"] < 0 and good["rmse_model"] < good["rmse_against"]
    assert (table["p_holm"] >= table["p_value"]).all()


def test_c2_summary_labels_exploratory_families_and_counts_both_ways():
    from src.experiments.outputs import _prespecified_lines

    tests = pd.DataFrame(
        [
            (
                "pre-specified",
                "B",
                "normal",
                "all",
                "m1",
                "dfm",
                1.4,
                1.7,
                0.01,
                "model better",
            ),
            (
                "pre-specified",
                "B",
                "normal",
                "all",
                "m2",
                "dfm",
                1.9,
                1.7,
                0.06,
                "model worse",
            ),
            (
                "pre-specified",
                "B",
                "normal",
                "all",
                "m3",
                "dfm",
                1.6,
                1.7,
                0.9,
                "not significant",
            ),
            (
                "exploratory",
                "E",
                "normal",
                "all",
                "m1",
                "bridge",
                1.4,
                1.5,
                0.7,
                "not significant",
            ),
        ],
        columns=[
            "status",
            "family",
            "episode",
            "block",
            "model",
            "against",
            "rmse_model",
            "rmse_against",
            "p_holm",
            "finding",
        ],
    )
    text = "\n".join(_prespecified_lines(tests, 0.1))
    assert "**B** (normal): 1 of 3 comparisons significantly favour" in text
    assert "Significantly worse: 1 — m2 vs dfm" in text
    assert "*exploratory, added after seeing C2:* **E**" in text


def test_advantage_concentration_flags_a_lead_carried_by_one_quarter():
    errors = pd.DataFrame(
        {"dfm": np.r_[1.0, np.full(15, 1.0)], "m": np.r_[10.0, np.full(15, 0.5)]},
        index=pd.MultiIndex.from_arrays(
            [DATES, QUARTERS], names=["nowcast_date", "target_quarter"]
        ),
    )
    row = metrics.advantage_concentration(errors, top=1).iloc[0]
    assert row["top1_share"] > 1.0
    assert row["share_quarters_benchmark_wins"] == pytest.approx(1 / 16)


def test_switch_uses_the_dfm_exactly_when_the_signal_is_on():
    from src.models.switching import switch

    rows = _rows("dfm", "", np.full(16, 1.0)) + _rows("m", "a", np.full(16, 3.0))
    preds = pd.DataFrame(rows).assign(yq10=np.nan, yq50=np.nan, yq90=np.nan)
    signal = pd.DataFrame({"nowcast_date": DATES, "stress": [True] * 4 + [False] * 12})
    out = switch(preds, signal, ["m:a"]).set_index("nowcast_date")
    errors = out["yhat"] - TARGET.to_numpy()
    np.testing.assert_allclose(errors.iloc[:4], 1.0)
    np.testing.assert_allclose(errors.iloc[4:], 3.0)
    assert set(out["model"]) == {"switch"} and set(out["variant"]) == {"m:a"}
    assert out[["yq10", "yq50", "yq90"]].isna().all().all()


def test_switch_labels_never_count_as_tsfm_strategies():
    from src.experiments.outputs import _calm_attribution, _covariate_lines

    errors = _errors_table(
        {
            ("full", "dfm"): 3.0,
            ("full", "bridge"): 4.0,
            ("full", "chronos2:aggregate_q"): 5.0,
            ("full", "chronos2:covariates"): 4.5,
            ("full", "switch:chronos2:covariates"): 3.1,
            ("normal", "bridge"): 1.5,
            ("normal", "chronos:masked_blocks"): 1.45,
            ("normal", "switch:chronos:masked_blocks"): 1.4,
        }
    )
    assert "switch" not in "\n".join(_covariate_lines(errors))
    calm = errors[errors["episode"] == "normal"]
    text = _calm_attribution(calm, calm_dfm=1.7)
    assert "switch" not in text and "chronos +3.3%" in text


def test_scarcity_summary_reports_each_window_and_its_tests():
    from src.experiments.outputs import _scarcity_lines

    rmse = pd.DataFrame(
        {
            "model": ["dfm", "bridge", "chronos:aggregate_q"],
            "full_20q": [4.0, 5.0, 3.5],
            "normal_20q": [2.0, 1.8, 1.6],
            "full_expanding": [2.9, 4.6, 7.3],
            "normal_expanding": [1.7, 1.5, 1.6],
        }
    )
    tests = pd.DataFrame(
        [
            (
                "W20_tsfm_vs_dfm",
                "chronos:aggregate_q",
                "normal",
                1.6,
                2.0,
                0.03,
                "model better",
            )
        ],
        columns=[
            "family",
            "model",
            "episode",
            "rmse_model",
            "rmse_against",
            "p_holm",
            "finding",
        ],
    )
    text = "\n".join(_scarcity_lines(rmse, tests))
    assert "**W = 20q**: most accurate chronos:aggregate_q (3.500)" in text
    assert "dfm 1.38x" in text
    assert "**W20_tsfm_vs_dfm**: 1 of 1 comparisons significantly favour" in text


def test_hybrid_summary_lists_every_hybrid_against_the_dfm():
    from src.experiments.outputs import _hybrid_lines

    errors = _errors_table(
        {
            ("full", "dfm"): 2.9,
            ("full", "hybrid_dfm:chronos"): 2.8,
            ("full", "hybrid_dfm:ar"): 2.85,
            ("normal", "dfm"): 1.7,
            ("normal", "hybrid_dfm:chronos"): 1.6,
            ("normal", "hybrid_dfm:ar"): 1.65,
        }
    )
    text = " ".join(_hybrid_lines(errors))
    assert "dfm 2.900 / 1.700" in text and "hybrid_dfm:chronos 2.800 / 1.600" in text
    assert "make hybrid" in " ".join(
        _hybrid_lines(_errors_table({("full", "dfm"): 1.0}))
    )


def test_oecd_summary_counts_findings_per_comparator(tmp_path):
    from src.experiments.outputs import _oecd_lines

    pd.DataFrame(
        [
            ("O1", "normal", "m1", "bridge", 0.001, "model better"),
            ("O1", "normal", "m2", "bridge", 0.9, "not significant"),
            ("O1", "normal", "m1", "dfm", 1.0, "not significant"),
        ],
        columns=["family", "episode", "model", "against", "p_holm", "finding"],
    ).to_csv(tmp_path / "pooled_tests.csv", index=False)
    pd.DataFrame({"country": ["A", "B"], "included": [True, False]}).to_csv(
        tmp_path / "country_selection.csv", index=False
    )
    text = "\n".join(_oecd_lines(tmp_path))
    assert "1 countries" in text
    assert "**O1** vs bridge (normal): 1 of 2 favour the first model — m1" in text
    assert "**O1** vs dfm (normal): 0 of 1" in text
    assert "Not run" in "\n".join(_oecd_lines(tmp_path / "missing"))
