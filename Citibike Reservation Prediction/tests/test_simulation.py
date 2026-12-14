"""Testy symulacji: dane syntetyczne są powtarzalne, mają realistyczny rytm i trafiają do API w poprawnym formacie."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.predict import MIN_HISTORY_HOURS, MIN_WEATHER_HOURS, predict_one
from src.simulation import demand_pattern, simulate_history, simulate_weather, station_scale
from tests.test_predict import online_env  # noqa: F401  (fixture `online_env`)


def test_simulation_is_reproducible_and_has_the_required_shape():
    a = simulate_history("A", "2025-06-15 17:00", level=1.0, seed=1)
    b = simulate_history("A", "2025-06-15 17:00", level=1.0, seed=1)
    assert a == b and len(a) == MIN_HISTORY_HOURS and min(a) >= 0
    assert a != simulate_history("A", "2025-06-15 17:00", seed=2)
    assert len(simulate_weather(18, 0, 10)) == MIN_WEATHER_HOURS


def test_pattern_has_commuter_peaks_on_workdays_and_a_single_afternoon_peak_on_weekends():
    workday = demand_pattern(pd.date_range("2025-06-16", periods=24, freq="h"))  # poniedziałek
    weekend = demand_pattern(pd.date_range("2025-06-14", periods=24, freq="h"))  # sobota
    assert workday[17] > workday[12] > workday[3] and workday[8] > workday[11]  # dwa szczyty z dołkiem w południe
    assert weekend.argmax() in (13, 14, 15) and weekend[8] < weekend[14]


def test_level_rain_and_station_scale_move_the_history_in_the_expected_direction():
    low = np.mean(simulate_history("A", "2025-06-15 17:00", level=0.5, seed=3))
    high = np.mean(simulate_history("A", "2025-06-15 17:00", level=1.5, seed=3))
    assert high > 2 * low
    dry, wet = simulate_history("A", "2025-06-15 17:00", seed=4), simulate_history("A", "2025-06-15 17:00", rain_mm=6, seed=4)
    assert sum(wet[-3:]) < sum(dry[-3:]) and wet[:-3] == dry[:-3]  # deszcz zmienia tylko ostatnie 3 godziny
    assert station_scale("A") == station_scale("A") and station_scale("A") != station_scale("B")
    rain = simulate_weather(10, 6, 5)
    assert sum(r["precipitation"] for r in rain) == 6 and rain[-1]["precipitation"] == 2 and rain[0]["precipitation"] == 0


def test_simulated_request_is_accepted_by_the_predictor(online_env):  # noqa: F811
    t = "2024-08-12 17:00"
    out = predict_one(online_env["art"], "A", t, simulate_history("A", t), simulate_weather(20, 0, 10))
    assert out["forecast_mean"] >= 0 and out["forecast_quantile"] >= 0 and out["missing_features"] == []