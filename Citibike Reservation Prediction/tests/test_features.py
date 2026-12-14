"""Testy cech: poprawność opóźnień po czasie, brak wycieku z przyszłości, kalendarz, liczba cech."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import features as ft

FCFG = {
    "lags": [1, 2, 24, 168],
    "rolling_windows": [6, 24, 168],
    "ratio_windows": [24, 168],
    "same_hour_weeks": 4,
    "use_current_weather": False,
    "city_center": {"lat": 40.758, "lng": -73.9855},
}


def make_inputs(days: int = 40, stations=("A", "B"), seed: int = 0):
    rng = np.random.default_rng(seed)
    hours = pd.date_range("2024-06-01", periods=24 * days, freq="h")
    panel = pd.concat(
        [
            pd.DataFrame(
                {
                    "station_id": s,
                    "hour": hours,
                    "departures": rng.poisson(5, len(hours)).astype("int32"),
                    "split": np.where(np.arange(len(hours)) < len(hours) * 0.6, "train", "valid"),
                }
            )
            for s in stations
        ],
        ignore_index=True,
    )
    weather = pd.DataFrame(
        {
            "hour": hours,
            "temperature_2m": rng.normal(20, 5, len(hours)),
            "precipitation": rng.exponential(0.2, len(hours)),
            "wind_speed_10m": rng.normal(10, 3, len(hours)),
        }
    )
    station_info = pd.DataFrame(
        {"station_id": list(stations), "station_name": "x", "lat": [40.758, 40.70][: len(stations)],
         "lng": [-73.9855, -74.01][: len(stations)], "trips": 1}
    )
    holidays_df = pd.DataFrame({"date": pd.to_datetime(["2024-07-04"]), "holiday": ["Independence Day"]})
    return panel, station_info, weather, holidays_df, {"features": dict(FCFG), "data": {"min_features": 8}}


def build(panel, stations, weather, holidays_df, cfg):
    return ft.build_features(panel, stations, weather, holidays_df, cfg)


def test_lags_are_computed_by_time_not_by_row():
    panel, stations, weather, holidays_df, cfg = make_inputs()
    panel["departures"] = (panel["hour"] - panel["hour"].min()).dt.total_seconds().astype(int) // 3600
    gap_hour = pd.Timestamp("2024-06-10 12:00")
    panel = panel[panel["hour"] != gap_hour]  # luka w danych (np. zmiana czasu)

    table, _ = build(panel, stations, weather, holidays_df, cfg)
    a = table[table["station_id"] == "A"].set_index("hour")

    t = pd.Timestamp("2024-06-20 09:00")
    assert a.loc[t, "lag_24"] == a.loc[t - pd.Timedelta(hours=24), "departures"]
    assert a.loc[t, "lag_168"] == a.loc[t - pd.Timedelta(hours=168), "departures"]
    assert np.isnan(a.loc[gap_hour + pd.Timedelta(hours=1), "lag_1"])  # poprzedniej godziny nie ma
    assert np.isnan(a.loc[gap_hour + pd.Timedelta(hours=24), "lag_24"])  # po tej luce NIE bierzemy sąsiedniego wiersza


def test_rolling_mean_excludes_current_hour():
    panel, stations, weather, holidays_df, cfg = make_inputs()
    table, _ = build(panel, stations, weather, holidays_df, cfg)
    a = table[table["station_id"] == "A"].reset_index(drop=True)
    i = 100
    expected = a.loc[i - 24 : i - 1, "departures"].mean()
    assert a.loc[i, "roll_mean_24"] == pytest.approx(expected)


def test_no_leakage_from_the_future():
    """Zmiana popytu i pogody od godziny t0 w górę nie może zmienić cech wierszy z godzin <= t0."""
    panel, stations, weather, holidays_df, cfg = make_inputs()
    base, _ = build(panel, stations, weather, holidays_df, cfg)

    t0 = pd.Timestamp("2024-06-25 10:00")
    panel2, weather2 = panel.copy(), weather.copy()
    panel2.loc[panel2["hour"] >= t0, "departures"] = 999
    weather2.loc[weather2["hour"] >= t0, ["temperature_2m", "precipitation", "wind_speed_10m"]] = 99.0
    changed, _ = build(panel2, stations, weather2, holidays_df, cfg)

    feature_cols = [c for c in base.columns if c not in ("station_id", "hour", "split", "departures")]
    mask = base["hour"] <= t0
    pd.testing.assert_frame_equal(
        base.loc[mask, feature_cols].reset_index(drop=True),
        changed.loc[mask, feature_cols].reset_index(drop=True),
    )
    assert not base.loc[~mask, feature_cols].equals(changed.loc[~mask, feature_cols])  # test nie jest pusty


def test_current_weather_flag_introduces_dependence_on_time_t():
    panel, stations, weather, holidays_df, cfg = make_inputs()
    cfg["features"]["use_current_weather"] = True
    base, groups = build(panel, stations, weather, holidays_df, cfg)
    assert "temp_now" in groups["pogoda_z_przeszlosci"]

    t0 = pd.Timestamp("2024-06-25 10:00")
    weather2 = weather.copy()
    weather2.loc[weather2["hour"] == t0, "temperature_2m"] = 99.0
    changed, _ = build(panel, stations, weather2, holidays_df, cfg)
    row = base["hour"] == t0
    assert (base.loc[row, "temp_now"] != changed.loc[row, "temp_now"]).all()


def test_calendar_and_holiday_flags():
    panel, stations, weather, holidays_df, cfg = make_inputs(days=60)
    table, _ = build(panel, stations, weather, holidays_df, cfg)
    a = table[table["station_id"] == "A"].set_index("hour")
    sat = a.loc[pd.Timestamp("2024-06-08 10:00")]  # sobota
    thu_holiday = a.loc[pd.Timestamp("2024-07-04 10:00")]  # czwartek, święto
    wed = a.loc[pd.Timestamp("2024-07-03 10:00")]
    assert sat["is_weekend"] == 1 and sat["is_day_off"] == 1
    assert thu_holiday["is_weekend"] == 0 and thu_holiday["is_holiday"] == 1 and thu_holiday["is_day_off"] == 1
    assert wed["is_day_off"] == 0 and wed["hour_of_day"] == 10 and wed["day_of_week"] == 2


def test_station_features_and_feature_count():
    panel, stations, weather, holidays_df, cfg = make_inputs()
    table, groups = build(panel, stations, weather, holidays_df, cfg)
    names = [c for g in groups.values() for c in g]
    assert len(names) == len(set(names)) >= cfg["data"]["min_features"]
    a = table[table["station_id"] == "A"].iloc[0]
    assert a["dist_center_km"] < 0.1  # stacja A leży w centrum odniesienia
    assert table.loc[table["station_id"] == "A", "station_code"].nunique() == 1
    assert table["station_code"].nunique() == 2
    assert table.loc[table["station_id"] == "A", "days_since_first_obs"].iloc[0] == 0.0



def test_weather_must_cover_the_panel():
    """Zbyt krótka pogoda ma zatrzymać przebieg, a nie dać cichych braków w cechach."""
    panel, stations, weather, holidays_df, cfg = make_inputs()
    short_weather = weather[weather["hour"] < weather["hour"].min() + pd.Timedelta(days=5)]
    with pytest.raises(ValueError, match="Pogoda pokrywa"):
        build(panel, stations, short_weather, holidays_df, cfg)