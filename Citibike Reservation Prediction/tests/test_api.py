"""Testy API: poprawne zapytanie, walidacja wejścia (Pydantic), błędy 404 i 422, obsługa braków w historii."""

from __future__ import annotations

import copy

import numpy as np
import pytest
from fastapi.testclient import TestClient

from api.app import create_app
from src.predict import MIN_HISTORY_HOURS, predict_one
from tests.test_predict import history, online_env, weather_history  # noqa: F401  (fixture `online_env`)

TARGET = "2024-08-12T10:00:00"


@pytest.fixture
def client(online_env):  # noqa: F811
    with TestClient(create_app(online_env["art"])) as c:
        yield c


@pytest.fixture
def payload(online_env):  # noqa: F811
    return {
        "station_id": "A",
        "target_hour": TARGET,
        "recent_departures": history(online_env, "A", TARGET),
        "recent_weather": weather_history(online_env, TARGET),
    }


def test_health_and_model_info(client):
    assert client.get("/health").json() == {"status": "ok", "model_loaded": True}
    info = client.get("/model/info").json()
    assert info["model"] == "lightgbm" and info["quantile"] == 0.75 and info["known_stations"] == 2
    assert info["trained_on"] == ["train", "valid"] and info["n_features"] >= 8


def test_predict_returns_forecasts_identical_to_the_python_function(client, online_env, payload):  # noqa: F811
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    body = response.json()
    direct = predict_one(online_env["art"], "A", TARGET, payload["recent_departures"], payload["recent_weather"])
    assert body["forecast_mean"] == pytest.approx(direct["forecast_mean"])
    assert body["forecast_quantile"] == pytest.approx(direct["forecast_quantile"])
    assert np.isfinite([body["forecast_mean"], body["forecast_quantile"]]).all() and body["forecast_mean"] >= 0
    assert body["quantile"] == 0.75 and body["missing_features"] == [] and body["station_id"] == "A"
    assert client.post("/predict", json=payload).json() == body  # powtarzalność


def test_predict_accepts_missing_hours_and_reports_missing_features(client, payload):
    payload["recent_departures"][-1] = None  # brak godziny tuż przed prognozą
    body = client.post("/predict", json=payload).json()
    assert "lag_1" in body["missing_features"] and body["forecast_mean"] >= 0


def test_unknown_station_is_404(client, payload):
    payload["station_id"] = "NIEZNANA"
    response = client.post("/predict", json=payload)
    assert response.status_code == 404 and "Nieznana stacja" in response.json()["detail"]


@pytest.mark.parametrize(
    "mutation, expected",
    [
        (lambda p: p.update(recent_departures=p["recent_departures"][-(MIN_HISTORY_HOURS - 1):]), "at least"),  # historia za krótka
        (lambda p: p["recent_departures"].__setitem__(5, -3), "greater than or equal to 0"),  # ujemny licznik
        (lambda p: p["recent_departures"].__setitem__(5, 100000), "less than or equal to 500"),  # nierealny licznik
        (lambda p: p.update(target_hour="2024-08-12T10:30:00"), "pełną godziną"),
        (lambda p: p.update(target_hour="2024-08-12T10:00:00+02:00"), "bez strefy czasowej"),
        (lambda p: p.update(recent_weather=p["recent_weather"][-5:]), "at least"),
        (lambda p: p["recent_weather"][3].update(temperature_2m=500), "less than or equal to 60"),
        (lambda p: p["recent_weather"][3].update(precipitation=-1), "greater than or equal to 0"),
        (lambda p: p.pop("station_id"), "Field required"),
    ],
)
def test_invalid_input_is_rejected_with_422(client, payload, mutation, expected):
    bad = copy.deepcopy(payload)
    mutation(bad)
    response = client.post("/predict", json=bad)
    assert response.status_code == 422
    assert expected in response.text


def test_time_before_the_station_existed_is_422(client, payload):
    payload["target_hour"] = "2024-05-01T10:00:00"
    response = client.post("/predict", json=payload)
    assert response.status_code == 422 and "działa w danych od" in response.json()["detail"]