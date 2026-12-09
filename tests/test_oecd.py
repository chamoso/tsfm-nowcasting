from __future__ import annotations
import numpy as np
import pandas as pd
import pytest


def _gdp_editions() -> pd.DataFrame:
    quarters = pd.to_datetime(["2010-01-01", "2010-04-01", "2010-07-01"])
    e = pd.to_datetime(["2010-07-01", "2010-08-01", "2010-09-01", "2010-10-01"])
    return pd.DataFrame(
        {
            e[0]: [100.0, np.nan, np.nan],
            e[1]: [100.0, 101.0, np.nan],
            e[2]: [100.5, 102.0, np.nan],
            e[3]: [100.5, 102.0, 103.0],
        },
        index=quarters,
    )


def test_target_is_growth_inside_the_second_edition_containing_the_quarter():
    from src.data.oecd_panel import second_release_target

    target = second_release_target(_gdp_editions()).set_index("obs_date")
    q2 = target.loc[pd.Timestamp("2010-04-01")]
    assert q2["gdp_growth_qoq_saar"] == pytest.approx(400 * np.log(102.0 / 100.5))
    assert q2["first_release"] == pd.Timestamp("2010-08-01")
    assert q2["second_release_vintage"] == pd.Timestamp("2010-09-01")
    assert pd.Timestamp("2010-07-01") not in target.index


def test_calendar_nowcasts_each_quarter_until_its_first_release():
    from src.data.oecd_panel import calendar, second_release_target

    matrix = _gdp_editions()
    target = second_release_target(matrix)
    editions = pd.date_range("2010-03-01", "2010-10-01", freq="MS")
    cal = calendar(target, editions, "2010-01-01", "2010-12-31")
    q2 = cal[cal["target_quarter"] == pd.Timestamp("2010-04-01")]
    assert list(q2["nowcast_date"]) == list(
        pd.date_range("2010-04-01", "2010-07-01", freq="MS")
    )
    assert (cal["nowcast_date"] < cal["release_date"]).all()


def test_country_rule_needs_gdp_and_four_core_indicators(monkeypatch):
    from src.data import oecd_panel

    shares = {
        "AAA": {
            "B1GQ_Q": 1.0,
            **{m: 1.0 for m in oecd_panel.CORE},
            "EMP": 0.5,
            "LI_AA": 1.0,
        },
        "BBB": {
            "B1GQ_Q": 1.0,
            **{m: 1.0 if i < 3 else 0.0 for i, m in enumerate(oecd_panel.CORE)},
            "EMP": 1.0,
            "LI_AA": 1.0,
        },
        "CCC": {
            "B1GQ_Q": 0.9,
            **{m: 1.0 for m in oecd_panel.CORE},
            "EMP": 1.0,
            "LI_AA": 1.0,
        },
    }
    monkeypatch.setattr(oecd_panel, "coverage", lambda c, editions=None: shares[c])
    table = oecd_panel.select_countries(["AAA", "BBB", "CCC"], editions=[]).set_index(
        "country"
    )
    series = table.loc["AAA", "series"].split()
    assert table.loc["AAA", "included"] and "EMP" not in series
    assert "LI_AA" in series
    assert not table.loc["BBB", "included"]
    assert not table.loc["CCC", "included"]


def _country_frame(rng, model_scale, n_quarters=40):
    quarters = pd.date_range("2005-01-01", periods=n_quarters, freq="QS")
    rows = []
    for q in quarters:
        shock = rng.normal()
        for k in range(3):
            date = q + pd.DateOffset(months=k)
            for label, factor in model_scale.items():
                rows.append(
                    {
                        "label": label,
                        "nowcast_date": date,
                        "target_quarter": q,
                        "error": factor * (shock + 0.3 * rng.normal()),
                        "episode": "normal",
                    }
                )
    return pd.DataFrame(rows)


def test_pooled_test_is_scale_free_across_countries():
    from src.eval.pooled import pooled_dm

    rng = np.random.default_rng(0)
    a = _country_frame(rng, {"tsfm": 0.8, "dfm": 1.0})
    b = _country_frame(rng, {"tsfm": 0.8, "dfm": 1.0})
    scale = {
        "A": float((a[a.label == "dfm"].error ** 2).mean()),
        "B": float((b[b.label == "dfm"].error ** 2).mean()),
    }
    base = pooled_dm({"A": a, "B": b}, "tsfm", "dfm", scale)
    b10 = b.assign(error=b.error * 10)
    scaled = pooled_dm(
        {"A": a, "B": b10}, "tsfm", "dfm", {**scale, "B": scale["B"] * 100}
    )
    assert scaled["dm_stat"] == pytest.approx(base["dm_stat"])
    assert (
        base["dm_stat"] < 0 and base["n_countries"] == 2 and (base["n_quarters"] == 40)
    )


def test_pooled_family_holm_adjusts_and_labels_direction():
    from src.eval.pooled import pooled_family

    rng = np.random.default_rng(1)
    errors = {
        c: _country_frame(rng, {"good": 0.5, "bad": 1.5, "dfm": 1.0}) for c in "ABC"
    }
    scale = {c: 1.0 for c in "ABC"}
    table = pooled_family(
        errors,
        "O",
        {"models": ["good", "bad"], "against": ["dfm"], "episodes": ["full"]},
        scale,
    ).set_index("model")
    assert table.loc["good", "finding"] == "model better"
    assert table.loc["bad", "finding"] == "model worse"
    assert (table["p_holm"] >= table["p_value"]).all()


def test_generated_configs_cap_thresholds_and_keep_the_selected_dfm(
    tmp_path, monkeypatch
):
    import yaml
    from src.experiments import oecd_confirmation as oc

    monkeypatch.setattr(oc, "CONFIG_DIR", tmp_path)
    settings = {**oc._settings(), "output_root": str(tmp_path / "out")}
    oc._write_experiments("XXX", settings, k=2, p=1, header="# test\n")
    expanding = yaml.safe_load((tmp_path / "experiment_XXX.yaml").read_text())
    window = yaml.safe_load((tmp_path / "experiment_XXX_w20.yaml").read_text())
    assert expanding["models"]["econ"]["dfm"]["min_obs"] == 24
    assert window["models"]["econ"]["dfm"]["min_obs"] == 16
    assert window["training_window_quarters"] == 20
    for body in (expanding, window):
        assert body["models"]["econ"]["dfm"]["k_factors"] == 2
        assert body["models"]["ml"] == {}
