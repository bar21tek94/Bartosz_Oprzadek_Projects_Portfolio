"""Dane SYNTETYCZNE do demonstracji (tryb symulacji w aplikacji Streamlit).

Żadne dane Citi Bike nie są potrzebne ani użyte: historia odjazdów to losowy proces z dobowym rytmem (szczyty
dojazdowe w dni robocze, jedno szerokie maksimum w weekend), sezonowością i poziomem zależnym od stacji. Służy tylko
do pokazania, jak model reaguje na zmianę godziny, pogody i poziomu popytu. NIE jest to prognoza dla prawdziwej stacji.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from src.predict import MIN_HISTORY_HOURS, MIN_WEATHER_HOURS


def station_scale(station_id: str) -> float:
    """Powtarzalny "rozmiar" stacji wyznaczony z jej identyfikatora (bez używania prawdziwych danych)."""
    seed = int(hashlib.sha1(station_id.encode()).hexdigest()[:8], 16)
    return float(np.random.default_rng(seed).lognormal(0.0, 0.45))


def demand_pattern(hours: pd.DatetimeIndex) -> np.ndarray:
    """Typowy popyt w godzinie: dni robocze mają szczyty o 8:00 i 17:30, weekend jeden szczyt po południu."""
    h = hours.hour.to_numpy() + 0.0
    weekend = hours.day_of_week.to_numpy() >= 5
    workday_curve = 6 * np.exp(-((h - 8) ** 2) / 4) + 9 * np.exp(-((h - 17.5) ** 2) / 5) + 2
    weekend_curve = 8 * np.exp(-((h - 14) ** 2) / 18) + 1
    season = 1 + 0.45 * np.sin(2 * np.pi * (hours.day_of_year.to_numpy() - 110) / 365.25)
    return (np.where(weekend, weekend_curve, workday_curve) + 0.5) * season


def simulate_history(station_id: str, target_hour, level: float = 1.0, rain_mm: float = 0.0, seed: int = 0) -> list[int]:
    """Odjazdy z `MIN_HISTORY_HOURS` godzin przed `target_hour` (ostatni element = godzina tuż przed prognozą)."""
    t = pd.Timestamp(target_hour)
    hours = pd.date_range(end=t - pd.Timedelta(hours=1), periods=MIN_HISTORY_HOURS, freq="h")
    mean = demand_pattern(hours) * station_scale(station_id) * level
    if rain_mm > 0:  # ostatnie 3 godziny z deszczem: popyt niższy (ten sam mechanizm, który widać w danych)
        mean[-3:] *= 0.65
    rng = np.random.default_rng([seed, int(hashlib.sha1(station_id.encode()).hexdigest()[:6], 16)])
    return [int(v) for v in rng.poisson(np.clip(mean, 0.05, None))]


def simulate_weather(temperature: float, rain_mm: float, wind: float, n: int = MIN_WEATHER_HOURS) -> list[dict]:
    """Pogoda z `n` godzin: stała temperatura (z lekkim rytmem dobowym), opad rozłożony na ostatnie 3 godziny."""
    rows = []
    for i in range(n):
        hours_ago = n - i  # i = 0 to najstarsza godzina
        rows.append(
            {
                "temperature_2m": float(np.clip(temperature + 2 * np.sin(2 * np.pi * i / 24), -60, 60)),
                "precipitation": float(rain_mm / 3) if hours_ago <= 3 else 0.0,
                "wind_speed_10m": float(np.clip(wind, 0, 300)),
            }
        )
    return rows