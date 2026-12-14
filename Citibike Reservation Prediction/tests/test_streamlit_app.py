"""Testy aplikacji Streamlit (AppTest: aplikacja uruchamiana bez przeglądarki): tryb symulacji, lokalne dane, monitoring, o modelu."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pytest
import streamlit as st
import yaml
from streamlit.testing.v1 import AppTest

from src.utils import write_json
from tests.test_predict import online_env  # noqa: F401  (fixture `online_env`)

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"
LOCAL = "Lokalne dane (train/valid)"


@pytest.fixture
def project(online_env, tmp_path, monkeypatch):  # noqa: F811
    """Mały projekt na dysku (modele, lista stacji, konfiguracja), na który wskazuje zmienna CITIBIKE_CONFIG."""
    art = online_env["art"]
    for sub in ("models", "reports", "processed", "external"):
        (tmp_path / sub).mkdir()
    joblib.dump(art.model, tmp_path / "models" / "model.joblib")
    joblib.dump(art.model_quantile, tmp_path / "models" / "model_quantile.joblib")
    write_json(tmp_path / "models" / "metadata.json", art.meta)
    write_json(tmp_path / "models" / "stations.json", art.stations)
    cfg = {
        "project": {"random_state": 42},
        "paths": {k: str(tmp_path / v) for k, v in (("models_dir", "models"), ("reports_dir", "reports"), ("processed_dir", "processed"), ("external_dir", "external"))},
        "features": art.cfg["features"],
        "holidays": art.cfg["holidays"],
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    monkeypatch.setenv("CITIBIKE_CONFIG", str(path))
    st.cache_resource.clear()
    return tmp_path


def run_app() -> AppTest:
    at = AppTest.from_file(str(APP), default_timeout=120)
    at.run()
    assert not at.exception, at.exception
    return at


def metric_values(at: AppTest) -> dict[str, str]:
    return {m.label: m.value for m in at.metric}


def slider(at: AppTest, prefix: str):
    return next(s for s in at.sidebar.slider if s.label.startswith(prefix))


def test_simulation_mode_shows_forecasts_and_the_synthetic_data_warning(project):
    at = run_app()
    values = metric_values(at)
    mean = float(values["Prognoza średnia (odjazdy w godzinie)"])
    quantile = float(next(v for k, v in values.items() if k.startswith("Prognoza kwantylowa")))
    assert mean >= 0 and quantile >= 0 and values["Rzeczywisty popyt"] == "—"
    assert any("syntetyczne" in i.value for i in at.info)  # tryb symulacji jest wyraźnie oznaczony
    assert any("Citi Bike" in c.value for c in at.sidebar.caption)  # zastrzeżenie o braku powiązań i licencji


def test_higher_demand_level_gives_a_higher_forecast(project):
    at = run_app()
    slider(at, "Poziom popytu").set_value(0.5)
    low = float(metric_values(at.run())["Prognoza średnia (odjazdy w godzinie)"])
    slider(at, "Poziom popytu").set_value(1.5)
    high = float(metric_values(at.run())["Prognoza średnia (odjazdy w godzinie)"])
    assert high > low


def test_ranking_and_weather_buttons_work(project):
    at = run_app()
    next(b for b in at.button if b.label.startswith("Oblicz prognozy")).click()
    at.run()
    assert not at.exception, at.exception
    assert len(at.session_state["ranking"]) == 2  # obie stacje z małego projektu
    next(b for b in at.button if b.label.startswith("Pokaż wpływ")).click()
    at.run()
    assert not at.exception, at.exception


def test_station_can_be_switched(project):
    at = run_app()
    at.sidebar.selectbox[0].select("B")
    assert not at.run().exception
    assert "Stacja B" in " ".join(c.value for c in at.caption)


def test_local_mode_uses_real_history_and_shows_the_actual_demand(online_env, project):  # noqa: F811
    table = online_env["table"].copy()
    table["split"] = "train"
    table.to_parquet(project / "processed" / "features.parquet", index=False)
    online_env["weather"].to_parquet(project / "external" / "weather_hourly.parquet", index=False)
    st.cache_resource.clear()

    at = run_app()
    assert LOCAL in at.sidebar.radio[0].options
    at.sidebar.radio[0].set_value(LOCAL)
    at.sidebar.date_input[0].set_value(date(2024, 8, 12))
    slider(at, "Godzina").set_value(10)
    at.run()
    assert not at.exception, at.exception
    actual = metric_values(at)["Rzeczywisty popyt"]
    expected = table[(table["station_id"] == "A") & (table["hour"] == "2024-08-12 10:00")]["departures"].iloc[0]
    assert float(actual) == float(expected)


def test_local_mode_is_hidden_without_local_data(project):
    at = run_app()
    assert at.sidebar.radio[0].options == ["Symulacja (dane syntetyczne)"]


def test_monitoring_tab_shows_info_without_a_report_and_the_recommendation_with_one(project):
    assert any("Brak raportu" in i.value for i in run_app().info)
    write_json(
        project / "reports" / "drift_report.json",
        {
            "recommendation": "retrain", "plan": "Plan retreningu: test",
            "thresholds": {"ks_stat_threshold": 0.1, "ks_p_threshold": 0.01, "min_flagged_features": 3},
            "months": [{"month": "2025-08", "drifting_features": ["lag_1"], "drift_alert": False, "alert": True}],
        },
    )  # fmt: skip
    at = run_app()
    assert any("RETRENING" in e.value for e in at.error)


def test_model_tab_shows_test_metrics_when_available(project):
    write_json(
        project / "reports" / "test_results.json",
        {
            "headline": {"model": {"mae": 3.1, "mae_ci95": [2.9, 3.3]}, "baseline": {"mae": 4.2}, "improvement_vs_baseline_pct": {"point": 25.0, "ci95": [20, 30]}},
            "decision": {"ratio": 3.0, "saving_quantile_vs_baseline_pct": {"point": 31.0}, "coverage_quantile_model": 0.748},
        },
    )  # fmt: skip
    values = metric_values(run_app())
    assert values["MAE modelu"] == "3.10" and values["Poprawa względem baseline'u"] == "25.0%"