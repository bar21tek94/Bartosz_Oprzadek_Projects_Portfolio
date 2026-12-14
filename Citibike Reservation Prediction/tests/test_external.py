#"""Testy drugiego źródła danych bez dostępu do internetu (odpowiedź API podstawiona ręcznie)."""

"""Testy drugiego źródła danych bez dostępu do internetu (odpowiedź API podstawiona ręcznie)."""

from __future__ import annotations

import copy

import pandas as pd
import pytest

from src import external


def test_parse_weather_keeps_nan_and_sorts():
    payload = {
        "hourly": {
            "time": ["2024-01-01T01:00", "2024-01-01T00:00"],
            "temperature_2m": [1.5, None],
            "precipitation": [0.0, 0.2],
            "wind_speed_10m": [10.0, 12.0],
        }
    }
    df = external.parse_weather(payload)
    assert list(df.columns) == ["hour", "temperature_2m", "precipitation", "wind_speed_10m"]
    assert df["hour"].is_monotonic_increasing
    assert pd.isna(df.loc[0, "temperature_2m"])  # braki nie są zgadywane na etapie pobierania


def test_weather_url_covers_whole_period(fake_site):
    cfg = fake_site["cfg"]
    cfg["weather"] = {
        "api_url": "https://example.org/archive",
        "latitude": 40.7,
        "longitude": -74.0,
        "hourly": ["temperature_2m", "precipitation"],
    }
    url = external.weather_url(cfg)
    assert "start_date=2024-01-01" in url and "end_date=2024-03-31" in url
    assert "hourly=temperature_2m%2Cprecipitation" in url


def test_holidays_contain_new_york_dates(fake_site):
    cfg = fake_site["cfg"]
    cfg["holidays"] = {"country": "US", "subdiv": "NY"}
    df = external.build_holidays(cfg)
    assert pd.Timestamp("2024-01-01") in set(df["date"])  # Nowy Rok


def test_weather_raw_file_name_depends_on_period(fake_site):
    """Próba (3 miesiące) i pełny przebieg nie mogą dzielić tego samego pliku pogody."""
    cfg = fake_site["cfg"]
    cfg["weather"] = {"api_url": "https://example.org/a", "latitude": 1, "longitude": 2,
                      "hourly": ["temperature_2m"], "raw_file": "weather_open_meteo.json"}
    full = copy.deepcopy(cfg)
    full["data"]["months"] = {"start": "2024-01", "end": "2025-12"}
    assert external.weather_raw_path(cfg) != external.weather_raw_path(full)
    assert "2024-01-01_2024-03-31" in external.weather_raw_path(cfg).name


def test_weather_coverage_check_rejects_too_short_series():
    hours = pd.date_range("2024-01-01 00:00", "2024-01-31 23:00", freq="h")
    weather = pd.DataFrame({"hour": hours})
    assert external.check_weather_coverage(weather, "2024-01-01", "2024-01-31") == 1.0
    with pytest.raises(RuntimeError, match="Pogoda pokrywa"):
        external.check_weather_coverage(weather, "2024-01-01", "2025-12-31")

def test_ssl_context_uses_certifi_bundle_and_falls_back_without_it(monkeypatch):
    """Kontekst SSL z certyfikatami z pakietu certifi; bez tego pakietu funkcja zwraca None (domyślne ustawienia systemu)."""
    import builtins
    import ssl

    from src import utils

    ctx = utils.ssl_context()
    assert isinstance(ctx, ssl.SSLContext) and ctx.verify_mode == ssl.CERT_REQUIRED and ctx.check_hostname

    real_import = builtins.__import__

    def without_certifi(name, *args, **kwargs):
        if name == "certifi":
            raise ImportError
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_certifi)
    assert utils.ssl_context() is None


def test_weather_download_passes_the_certifi_context_to_urlopen(fake_site, monkeypatch):
    """Pobieranie pogody używa kontekstu SSL z certifi (naprawa błędu 'certificate has expired' na starszych komputerach)."""
    import json
    import ssl

    cfg = fake_site["cfg"]
    cfg["weather"] = {
        "api_url": "https://example.org/archive", "latitude": 40.7, "longitude": -74.0, "raw_file": "weather_open_meteo.json",
        "hourly": ["temperature_2m", "precipitation", "wind_speed_10m"],
    }  # fmt: skip
    hours = pd.date_range("2024-01-01", "2024-03-31 23:00", freq="h")
    payload = {"hourly": {"time": [h.strftime("%Y-%m-%dT%H:%M") for h in hours], "temperature_2m": [1.0] * len(hours),
                          "precipitation": [0.0] * len(hours), "wind_speed_10m": [5.0] * len(hours)}}  # fmt: skip
    seen = {}

    class FakeResponse:
        def read(self):
            return json.dumps(payload).encode("utf-8")

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def fake_urlopen(request, timeout=None, context=None):
        seen["context"], seen["url"] = context, request.full_url
        return FakeResponse()

    monkeypatch.setattr(external.urllib.request, "urlopen", fake_urlopen)
    weather = external.download_weather(cfg)
    assert isinstance(seen["context"], ssl.SSLContext) and seen["url"].startswith("https://example.org/archive")
    assert len(weather) == len(hours)
