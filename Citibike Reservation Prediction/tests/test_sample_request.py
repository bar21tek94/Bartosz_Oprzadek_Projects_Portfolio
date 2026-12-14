"""Test przykładowego zapytania: z lokalnych danych powstaje zapytanie, które API przyjmuje i które daje tę samą
prognozę co model na cechach z treningu. Dane testowe (split == test) nie mogą wejść do zapytania."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.app import create_app
from src.sample_request import build_sample_request
from tests.test_predict import online_env, training_row  # noqa: F401  (fixture `online_env`)


@pytest.fixture
def local_data(online_env, tmp_path):  # noqa: F811
    table = online_env["table"].copy()
    hours = table["hour"]
    table["split"] = np.where(hours >= hours.min() + pd.Timedelta(days=120), "test", "train")
    (tmp_path / "processed").mkdir()
    (tmp_path / "external").mkdir()
    table.to_parquet(tmp_path / "processed" / "features.parquet", index=False)
    online_env["weather"].to_parquet(tmp_path / "external" / "weather_hourly.parquet", index=False)
    cfg = {**online_env["cfg"], "paths": {"processed_dir": str(tmp_path / "processed"), "external_dir": str(tmp_path / "external")}}
    return cfg, table


def test_sample_request_is_accepted_by_the_api_and_matches_the_model(online_env, local_data):  # noqa: F811
    cfg, table = local_data
    payload, actual = build_sample_request(cfg, "A", "2024-08-12 10:00")
    assert len(payload["recent_departures"]) == 672 and len(payload["recent_weather"]) == 24
    row = table[(table["station_id"] == "A") & (table["hour"] == pd.Timestamp("2024-08-12 10:00"))]
    assert actual == float(row["departures"].iloc[0])

    with TestClient(create_app(online_env["art"])) as client:
        response = client.post("/predict", json=payload)
    assert response.status_code == 200
    expected = max(float(online_env["art"].model.predict(training_row(online_env, "A", "2024-08-12 10:00"))[0]), 0.0)
    assert response.json()["forecast_mean"] == pytest.approx(expected)


def test_sample_request_never_reads_the_test_split(local_data):
    cfg, table = local_data
    last_non_test = table.loc[table["split"] != "test", "hour"].max()
    with pytest.raises(ValueError, match="po ostatniej godzinie"):
        build_sample_request(cfg, "A", last_non_test + pd.Timedelta(hours=5))  # godzina w okresie testowym
    payload, _ = build_sample_request(cfg, "A", last_non_test)
    assert pd.Timestamp(payload["target_hour"]) == last_non_test