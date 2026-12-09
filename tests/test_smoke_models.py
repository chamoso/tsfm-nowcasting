from __future__ import annotations
import numpy as np
import pandas as pd
import pytest


def _tiny_panel() -> tuple[pd.DataFrame, pd.Series]:
    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.normal(size=(60, 5)), columns=list("abcde"))
    y = pd.Series(rng.normal(size=60))
    return (X, y)


def _tiny_quarterly_panel(n_quarters: int = 40):
    rng = np.random.default_rng(7)
    months = pd.date_range("2000-01-01", periods=n_quarters * 3, freq="MS")
    factor = np.cumsum(rng.normal(scale=0.3, size=len(months)))
    X_monthly = pd.DataFrame(
        {f"ind{i}": factor + rng.normal(scale=1.0, size=len(months)) for i in range(4)},
        index=months,
    )
    quarters = pd.date_range("2000-01-01", periods=n_quarters, freq="QS")
    y_true = pd.Series(
        factor[2::3][:n_quarters] + rng.normal(scale=0.5, size=n_quarters),
        index=quarters,
        name="y",
    )
    X_ragged = X_monthly.copy()
    X_ragged.iloc[-2:] = np.nan
    return (X_ragged, y_true)


@pytest.mark.parametrize("model_name", ["bridge", "midas", "dfm"])
def test_econ_baselines_smoke(model_name):
    from src.data.features import quarterly_aggregate
    from src.models.econ_baselines import BridgeNowcaster, DFMNowcaster, MIDASNowcaster

    X_monthly, y = _tiny_quarterly_panel()
    y_train = y.iloc[:-1]
    X_quarterly = quarterly_aggregate(X_monthly)
    if model_name == "bridge":
        model = BridgeNowcaster(min_obs=8)
        model.fit(X_quarterly.iloc[:-1], y_train)
        forecast = model.predict(X_quarterly)
    elif model_name == "midas":
        model = MIDASNowcaster(n_lags=6, min_obs=8)
        model.fit(X_monthly, y_train, target_quarter=y.index[-1])
        forecast = model.predict(X_monthly)
    else:
        model = DFMNowcaster(min_obs=8)
        y_for_dfm = y.copy()
        y_for_dfm.iloc[-1] = float("nan")
        model.fit(X_monthly, y_for_dfm)
        forecast = model.predict(X_monthly)
    assert forecast.mean is not None
    assert np.isfinite(forecast.mean), f"{model_name} produced a non-finite nowcast"


def test_dfm_nowcasts_the_target_quarter_not_the_last_row():
    from src.models.econ_baselines import DFMNowcaster

    X_monthly, y = _tiny_quarterly_panel(n_quarters=48)
    target_quarter = y.index[-1]
    baseline = y.copy()
    baseline.iloc[-1] = float("nan")
    calm = DFMNowcaster(min_obs=8)
    calm.fit(X_monthly, baseline)
    calm_nowcast = calm.predict(X_monthly).mean
    shocked_panel = X_monthly.copy()
    months = pd.date_range(target_quarter, periods=3, freq="MS")
    shocked_panel.loc[shocked_panel.index.isin(months)] = -40.0
    shocked = DFMNowcaster(min_obs=8)
    shocked.fit(shocked_panel, baseline)
    shocked_nowcast = shocked.predict(shocked_panel).mean
    assert np.isfinite(calm_nowcast) and np.isfinite(shocked_nowcast)
    assert (
        shocked_nowcast < calm_nowcast
    ), "the nowcast ignored a collapse in the target quarter's monthly data — it is being read at the wrong period"


def test_fred_api_key_from_dotenv_file(monkeypatch, tmp_path):
    from src.data import alfred_client

    env_path = tmp_path / ".env"
    env_path.write_text("FRED_API_KEY=dotenv-test-key\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    assert alfred_client._api_key() == "dotenv-test-key"


def test_cache_path_accepts_string_paths():
    from src.data import alfred_client

    cache_path = alfred_client._cache_path("data/raw/fred", "vintagedates", "abc123")
    assert cache_path.parent.name == "vintagedates"
    assert cache_path.suffix == ".json"
    assert "abc123" in str(cache_path)


@pytest.mark.parametrize("model_name", ["random_forest", "xgboost", "lstm"])
def test_ml_baselines_smoke(model_name):
    from src.data.features import ml_design_matrix
    from src.models.ml_baselines import ML_MODEL_REGISTRY

    X_monthly, y = _tiny_quarterly_panel(n_quarters=48)
    target_quarter = y.index[-1]
    y_known = y.iloc[:-1]
    design = ml_design_matrix(X_monthly, target_quarter, y_known)
    assert design.index[-1] == target_quarter
    assert design.notna().all().all(), "design matrix must be fully imputed"
    params = {"lstm": {"epochs": 5, "window": 4, "min_obs": 12}}.get(model_name, {})
    model = ML_MODEL_REGISTRY[model_name](seed=7, **params)
    model.fit(design.loc[design.index < target_quarter], y_known)
    forecast = model.predict(design)
    assert np.isfinite(forecast.mean), f"{model_name} produced a non-finite nowcast"


def test_ml_design_matrix_excludes_the_target_quarter_value():
    from src.data.features import ml_design_matrix

    X_monthly, y = _tiny_quarterly_panel(n_quarters=40)
    target_quarter = y.index[-1]
    design = ml_design_matrix(X_monthly, target_quarter, y.iloc[:-1])
    lag_columns = [c for c in design.columns if c.startswith("target_lag")]
    assert lag_columns
    assert design.loc[target_quarter, lag_columns].notna().all()
    assert float(y.loc[target_quarter]) not in set(
        design.loc[target_quarter, lag_columns]
    )


@pytest.mark.parametrize("model_name", ["chronos", "chronos2", "lagllama", "timesfm"])
def test_tsfm_zero_shot_smoke(model_name):
    from src.models.tsfm_models import TSFM_REGISTRY

    cls = TSFM_REGISTRY[model_name]
    if not cls.available():
        pytest.skip(f"{model_name} is not installable in this environment")
    rng = np.random.default_rng(3)
    history = pd.Series(np.cumsum(rng.normal(size=48)))
    wrapper = cls()
    forecast = wrapper.predict(history, horizon=1)
    assert np.isfinite(forecast.mean)
    assert forecast.q10 is not None and forecast.q90 is not None
    assert forecast.q10 <= forecast.q90
    assert wrapper.stats.n_calls == 1 and wrapper.stats.seconds > 0
    paths = wrapper.forecast_paths([history.to_numpy()], horizon=3)
    assert paths.shape == (1, 3) and np.isfinite(paths).all()


@pytest.mark.parametrize("model_name", ["chronos2", "timesfm"])
def test_tsfm_covariate_smoke(model_name):
    from src.models.tsfm_models import TSFM_REGISTRY

    cls = TSFM_REGISTRY[model_name]
    if not cls.available():
        pytest.skip(f"{model_name} is not installable in this environment")
    rng = np.random.default_rng(5)
    driver = rng.normal(size=50)
    y = 0.5 + 2.0 * driver[:48] + rng.normal(scale=0.1, size=48)
    past = pd.DataFrame({"x": driver[:48]})
    future = pd.DataFrame({"x": driver[48:]})
    wrapper = cls()
    assert wrapper.supports_covariates
    forecast = wrapper.forecast_with_covariates(y, past, future, horizon=2)
    assert np.isfinite(forecast.mean)
    assert abs(forecast.mean - (0.5 + 2.0 * driver[49])) < 1.5
    if forecast.q10 is not None:
        assert forecast.q10 <= forecast.q90


def test_covariate_nowcast_passes_released_history_and_the_ragged_future():
    from src.experiments.run_backtest import _covariate_nowcast
    from src.models.tsfm_models import Forecast

    index = pd.date_range("2000-01-01", "2010-01-01", freq="MS")
    rng = np.random.default_rng(2)
    panel = pd.DataFrame(
        {"x": rng.normal(size=len(index)), "late": rng.normal(size=len(index))},
        index=index,
    )
    panel.loc[:"2004-12-01", "late"] = np.nan
    quarters = pd.date_range("2000-01-01", "2009-07-01", freq="QS")
    y = pd.Series(rng.normal(size=len(quarters)), index=quarters)
    y_train = y.reindex(pd.date_range("2000-01-01", "2010-01-01", freq="QS"))
    calls = {}

    class _Recorder:

        def forecast_with_covariates(self, history, past, future, horizon):
            calls.update(history=history, past=past, future=future, horizon=horizon)
            return Forecast(mean=1.0)

    forecast = _covariate_nowcast(
        _Recorder(), panel, pd.Timestamp("2010-01-01"), y_train
    )
    assert forecast.mean == 1.0
    assert calls["horizon"] == 2
    assert list(calls["future"].index) == [
        pd.Timestamp("2009-10-01"),
        pd.Timestamp("2010-01-01"),
    ]
    np.testing.assert_allclose(calls["history"], y.to_numpy())
    assert calls["past"].index.equals(y.index)
    late = calls["past"]["late"]
    assert (late.loc[:"2004-10-01"] == 0.0).all()
    assert late.loc["2005-01-01":].ne(0.0).all()


def test_lagllama_forecast_does_not_depend_on_earlier_calls():
    from src.models.tsfm_models import TSFM_REGISTRY

    cls = TSFM_REGISTRY["lagllama"]
    if not cls.available():
        pytest.skip("lagllama is not installable in this environment")
    rng = np.random.default_rng(11)
    a, b = (np.cumsum(rng.normal(size=40)), np.cumsum(rng.normal(size=40)))
    wrapper = cls()
    first = wrapper.predict_batch([a], horizon=1)[0].mean
    wrapper.predict_batch([b], horizon=1)
    wrapper.predict_batch([b], horizon=2)
    again = wrapper.predict_batch([a], horizon=1)[0].mean
    assert first == again


def test_covariate_nowcast_falls_back_to_the_univariate_model():
    from src.experiments.run_backtest import _covariate_nowcast
    from src.models.tsfm_models import Forecast

    index = pd.date_range("2000-01-01", "2009-12-01", freq="MS")
    panel = pd.DataFrame({"x": np.random.default_rng(4).normal(size=len(index))})
    panel.index = index
    quarters = pd.date_range("2000-01-01", "2009-07-01", freq="QS")
    y = pd.Series(np.random.default_rng(5).normal(size=len(quarters)), index=quarters)
    calls = {}

    class _Univariate:

        def predict(self, history, horizon):
            calls.update(history=history, horizon=horizon)
            return Forecast(mean=2.0)

        def forecast_with_covariates(self, *args, **kwargs):
            raise AssertionError("no covariate is usable at this date")

    forecast = _covariate_nowcast(_Univariate(), panel, pd.Timestamp("2010-01-01"), y)
    assert forecast.mean == 2.0
    assert calls["horizon"] == 2
    pd.testing.assert_series_equal(calls["history"], y)


def test_tsfm_short_history_returns_nan_instead_of_inventing_data():
    from src.models.tsfm_models import TSFM_REGISTRY

    cls = TSFM_REGISTRY["chronos"]
    if not cls.available():
        pytest.skip("chronos is not installable in this environment")
    wrapper = cls()
    forecast = wrapper.predict(pd.Series([1.0, 2.0, 3.0]), horizon=1)
    assert np.isnan(forecast.mean)
    assert wrapper.stats.n_calls == 0


def test_lstm_tracks_the_level_of_the_target():
    from src.data.features import ml_design_matrix
    from src.models.ml_baselines import LSTMNowcaster

    X_monthly, y = _tiny_quarterly_panel(n_quarters=60)
    y = y + 25.0
    target_quarter = y.index[-1]
    y_known = y.iloc[:-1]
    design = ml_design_matrix(X_monthly, target_quarter, y_known)
    model = LSTMNowcaster(window=4, hidden=16, epochs=40, min_obs=16, seed=1)
    model.fit(design.loc[design.index < target_quarter], y_known)
    nowcast = model.predict(design).mean
    assert np.isfinite(nowcast)
    assert (
        abs(nowcast - y_known.mean()) < 3 * y_known.std()
    ), f"LSTM nowcast {nowcast:.2f} is not on the scale of the target (mean {y_known.mean():.2f}, sd {y_known.std():.2f})"


def test_dfm_survives_series_not_yet_published():
    from src.models.econ_baselines import DFMNowcaster

    X_monthly, y = _tiny_quarterly_panel(n_quarters=48)
    X_monthly = X_monthly.copy()
    for name in ("not_yet_published_a", "not_yet_published_b"):
        X_monthly[name] = np.nan
    y_for_dfm = y.copy()
    y_for_dfm.iloc[-1] = float("nan")
    model = DFMNowcaster(min_obs=8)
    model.fit(X_monthly, y_for_dfm)
    assert np.isfinite(model.predict(X_monthly).mean)
    assert set(model.dropped_series) == {"not_yet_published_a", "not_yet_published_b"}


def test_error_table_scores_every_model_on_the_same_dates():
    from src.eval import metrics

    quarters = pd.date_range("2010-01-01", periods=12, freq="QS")
    dates = pd.date_range("2010-02-01", periods=12, freq="QS")
    target = pd.Series(np.linspace(-6, 6, 12), index=quarters)
    rows = []
    for i, (d, q) in enumerate(zip(dates, quarters)):
        rows.append(
            {
                "nowcast_date": d,
                "target_quarter": q,
                "yhat": target.iloc[i] + 1.0,
                "model": "steady",
                "variant": "",
                "run_id": "t",
            }
        )
        if abs(target.iloc[i]) < 3:
            rows.append(
                {
                    "nowcast_date": d,
                    "target_quarter": q,
                    "yhat": target.iloc[i],
                    "model": "quitter",
                    "variant": "",
                    "run_id": "t",
                }
            )
    preds = pd.DataFrame(rows)
    table = metrics.error_table(preds, target, benchmark="steady")
    cell = table[(table["episode"] == "full") & (table["block"] == "all")]
    counts = set(cell["n"])
    assert (
        len(counts) == 1
    ), f"models scored on different sample sizes: {cell.to_dict()}"
    assert int(cell["n"].iloc[0]) == int((target.abs() < 3).sum())


@pytest.mark.parametrize("pool", ["per_indicator", "diffusion_index"])
def test_midas_both_pooling_schemes_fit_and_predict(pool):
    from src.models.econ_baselines import MIDASNowcaster

    X_monthly, y = _tiny_quarterly_panel()
    model = MIDASNowcaster(n_lags=6, min_obs=8, pool=pool)
    model.fit(X_monthly, y.iloc[:-1], target_quarter=y.index[-1])
    assert np.isfinite(model.predict(X_monthly).mean)
    if pool == "per_indicator":
        assert len(model._specs) >= 1, "no indicator regression was retained"


def _quarter_sum_panel(n_quarters: int = 40):
    rng = np.random.default_rng(21)
    months = pd.date_range("2000-01-01", periods=3 * n_quarters, freq="MS")
    x = pd.DataFrame({"x": rng.normal(size=len(months))}, index=months)
    quarters = pd.date_range("2000-01-01", periods=n_quarters, freq="QS")
    y = pd.Series(x["x"].to_numpy().reshape(-1, 3).sum(axis=1), index=quarters)
    return (x, y)


def test_midas_windows_hold_the_same_months_in_training_and_nowcast():
    from src.models.econ_baselines import MIDASNowcaster

    x, y = _quarter_sum_panel()
    target = y.index[-1]
    model = MIDASNowcaster(n_lags=3, min_obs=8)
    model.fit(x, y.iloc[:-1], target_quarter=target)
    assert model._specs["x"][0] == 2
    assert model.predict(x).mean == pytest.approx(y.iloc[-1], abs=0.001)


def test_midas_never_reads_months_after_the_target_quarter():
    from src.models.econ_baselines import MIDASNowcaster

    x, y = _quarter_sum_panel()
    target = y.index[-2]
    model = MIDASNowcaster(n_lags=3, min_obs=8)
    model.fit(x, y.loc[y.index < target], target_quarter=target)
    before = model.predict(x).mean
    shifted = x.copy()
    shifted.loc[shifted.index > target + pd.DateOffset(months=2), "x"] = 1000.0
    model.fit(shifted, y.loc[y.index < target], target_quarter=target)
    assert model.predict(shifted).mean == pytest.approx(before)
    assert before == pytest.approx(y.loc[target], abs=0.001)


def test_midas_aligns_on_a_ragged_target_quarter():
    from src.models.econ_baselines import MIDASNowcaster

    x, y = _quarter_sum_panel()
    ragged = x.copy()
    ragged.iloc[-2:] = np.nan
    model = MIDASNowcaster(n_lags=3, min_obs=8)
    model.fit(ragged, y.iloc[:-1], target_quarter=y.index[-1])
    assert model._specs["x"][0] == 0
    assert np.isfinite(model.predict(ragged).mean)


def test_univariate_tsfm_forecasts_two_steps_when_the_last_quarter_is_out():
    from src.experiments.run_backtest import _steps_ahead

    quarters = pd.date_range("2000-01-01", periods=12, freq="QS")
    y = pd.Series(np.arange(12.0), index=quarters)
    assert _steps_ahead(y, quarters[-1] + pd.DateOffset(months=3)) == 1
    assert _steps_ahead(y, quarters[-1] + pd.DateOffset(months=6)) == 2
    assert _steps_ahead(y.iloc[:0], quarters[0]) == 1


def test_bridge_panel_ends_at_the_target_quarter_after_it_closes():
    from src.experiments.run_backtest import _quarterly_through
    from src.models.econ_baselines import BridgeNowcaster

    x, y = _quarter_sum_panel()
    target = y.index[-2]
    panel = x.loc[: target + pd.DateOffset(months=3)].copy()
    panel.iloc[-1] = np.nan
    quarterly = _quarterly_through(panel, target)
    assert quarterly.index[-1] == target
    bridge = BridgeNowcaster(min_obs=8)
    bridge.fit(quarterly.loc[quarterly.index < target], y.loc[y.index < target])
    assert bridge.predict(quarterly).mean == pytest.approx(y.loc[target], abs=1e-06)


def test_build_econ_models_supports_several_specs_of_one_estimator():
    from src.experiments.run_backtest import build_econ_models
    from src.models.econ_baselines import DFMNowcaster, MIDASNowcaster

    spec = {
        "dfm": {"k_factors": 3, "factor_order": 2},
        "dfm_k1": {"base": "dfm", "k_factors": 1, "factor_order": 1},
        "midas_diffusion": {"base": "midas", "pool": "diffusion_index"},
    }
    models = build_econ_models(spec)
    assert isinstance(models["dfm"], DFMNowcaster) and models["dfm"].k_factors == 3
    assert isinstance(models["dfm_k1"], DFMNowcaster)
    assert models["dfm_k1"].k_factors == 1
    assert isinstance(models["midas_diffusion"], MIDASNowcaster)
    assert models["midas_diffusion"].pool == "diffusion_index"
    assert spec["dfm_k1"]["base"] == "dfm", "the config mapping was mutated"
    with pytest.raises(KeyError):
        build_econ_models({"oops": {"base": "not_a_model"}})


def test_finetune_grid_computes_the_pretrained_point_once():
    from src.experiments.run_backtest import finetune_grid

    grid = finetune_grid("lora_ft", [0, 50, 200], [1e-05, 0.0001])
    variants = [v for _, _, v in grid]
    assert variants.count("lora_ft_steps0") == 1
    assert len(grid) == 1 + 2 * 2
    single = finetune_grid("lora_ft", [0, 50], [0.0001])
    assert [v for _, _, v in single] == ["lora_ft_steps0", "lora_ft_steps50"]


def test_ragged_completion_never_writes_into_a_training_row():
    from src.experiments.run_backtest import _complete_ragged_panel

    index = pd.date_range("2018-01-01", "2019-03-01", freq="MS")
    panel = pd.DataFrame({"lagging": np.arange(len(index), dtype=float)}, index=index)
    panel.loc["2018-12-01":, "lagging"] = np.nan

    class _Stub:

        def forecast_paths(self, histories, horizon):
            return np.full((len(histories), horizon), 999.0)

    done = _complete_ragged_panel(_Stub(), panel, pd.Timestamp("2019-01-01"))
    assert np.isnan(done.loc["2018-12-01", "lagging"]), "filled a training row"
    assert done.loc["2019-01-01":"2019-03-01", "lagging"].eq(999.0).all()


def test_ragged_completion_fills_the_whole_target_quarter():
    from src.experiments.run_backtest import _complete_ragged_panel, _quarterly_through

    index = pd.date_range("2018-01-01", "2019-01-01", freq="MS")
    panel = pd.DataFrame({"x": np.arange(len(index), dtype=float)}, index=index)
    panel.loc["2019-01-01", "x"] = np.nan

    class _Stub:

        def forecast_paths(self, histories, horizon):
            return np.full((len(histories), horizon), 999.0)

    target = pd.Timestamp("2019-01-01")
    done = _complete_ragged_panel(_Stub(), panel, target)
    assert list(done.loc["2019-01-01":, "x"]) == [999.0, 999.0, 999.0]
    assert _quarterly_through(done, target).loc[target, "x"] == 999.0


def test_f2_facets_show_every_primary_model_and_at_most_three_series():
    from src.experiments.outputs import _panel_groups

    models = [
        "bridge",
        "dfm",
        "dfm_k1",
        "midas",
        "midas_diffusion",
        "lstm",
        "random_forest",
        "xgboost",
        "chronos:aggregate_q",
        "chronos:masked_blocks",
        "chronos:lora_ft_steps0",
        "lagllama:aggregate_q",
        "lagllama:masked_blocks",
        "chronos2:aggregate_q",
        "chronos2:masked_blocks",
        "chronos2:covariates",
        "timesfm:aggregate_q",
        "timesfm:masked_blocks",
        "timesfm:covariates",
        "combo:mean",
        "dfm_balanced_panel",
    ]
    profile = pd.DataFrame({"model": models, "weeks_to_release": 1, "rmse": 1.0})
    groups = dict(_panel_groups(profile))
    drawn = {m for members in groups.values() for m, _, _ in members}
    for model in ("dfm", "bridge", "midas", "xgboost", "chronos2:covariates"):
        assert model in drawn
    assert all((len(members) <= 3 for members in groups.values()))
    colour = {m: c for members in groups.values() for m, _, c in members}
    assert colour["chronos:masked_blocks"] == colour["timesfm:masked_blocks"]
    assert "dfm_k1" not in drawn and "combo:mean" not in drawn


def test_family_classification_follows_the_estimator_not_the_name():
    from src.experiments.outputs import _family

    assert _family("dfm_k1") == "econometric"
    assert _family("midas_diffusion") == "econometric"
    assert _family("dfm_k1_balanced_panel") == "econometric"
    assert _family("xgboost:seed43") == "ml"
    assert _family("chronos:masked_blocks") == "tsfm"
    assert _family("chronos2:covariates") == "tsfm"
    assert _family("timesfm_balanced_panel:covariates") == "tsfm"
    assert _family("combo:median") == "combination"
    assert _family("switch:chronos2:covariates") == "switch"
