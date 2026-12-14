"""Prognoza "online": te same cechy co w treningu, liczone z historii przekazanej w zapytaniu.

Model był uczony na cechach z tabeli `features.parquet`. W działającym systemie takiej tabeli nie ma, więc zapytanie
niesie ze sobą historię: liczby odjazdów z ostatnich godzin przed prognozowaną godziną oraz pogodę z ostatnich godzin.
Żeby cechy "online" NIE rozjechały się z treningowymi, nie liczymy ich drugi raz własnym kodem. Budujemy mały panel
(historia + prognozowana godzina) i przepuszczamy go przez TĘ SAMĄ funkcję `build_features`, co w treningu. Test w
`tests/test_predict.py` sprawdza, że wynik jest identyczny z cechami z treningu.

Wspierane są tylko stacje, na których model był uczony (lista w `models/stations.json`).
"""

from __future__ import annotations

from dataclasses import dataclass

import holidays
import joblib
import numpy as np
import pandas as pd

from src.config import path_of
from src.features import WEATHER_SHORT, build_features
from src.utils import read_json

MIN_HISTORY_HOURS = 672  # 4 tygodnie: tyle wymaga cecha same_hour_mean_4w (krótsza historia dałaby inne cechy niż w treningu)
MAX_HISTORY_HOURS = 744
MIN_WEATHER_HOURS = 24


class UnknownStation(KeyError):
    """Model nie był uczony na tej stacji."""


class InvalidRequest(ValueError):
    """Zapytanie jest poprawne składniowo, ale niezgodne z danymi modelu."""


@dataclass
class Artifacts:
    cfg: dict
    model: object
    model_quantile: object
    meta: dict
    stations: dict


def load_artifacts(cfg: dict) -> Artifacts:
    models_dir = path_of(cfg, "models_dir")
    return Artifacts(
        cfg=cfg,
        model=joblib.load(models_dir / "model.joblib"),
        model_quantile=joblib.load(models_dir / "model_quantile.joblib"),
        meta=read_json(models_dir / "metadata.json"),
        stations=read_json(models_dir / "stations.json"),
    )


def holiday_table(cfg: dict, years: list[int]) -> pd.DataFrame:
    h = cfg["holidays"]
    cal = holidays.country_holidays(h["country"], subdiv=h.get("subdiv"), years=years)
    return pd.DataFrame({"date": pd.to_datetime(list(cal.keys())), "holiday": list(cal.values())})


def online_features(
    art: Artifacts,
    station_id: str,
    target_hour,
    recent_departures: list,
    recent_weather: list[dict],
) -> pd.DataFrame:
    """Jeden wiersz cech dla (stacja, godzina), w kolejności z `metadata.json`.

    `recent_departures`: liczby odjazdów z kolejnych godzin, OSTATNI element to godzina tuż przed `target_hour`
    (brakująca godzina = None). `recent_weather`: słowniki z kluczami temperature_2m, precipitation, wind_speed_10m
    dla kolejnych godzin, ostatni element to godzina tuż przed `target_hour`.
    """
    cfg = art.cfg
    if cfg["features"].get("use_current_weather"):
        raise InvalidRequest("Tryb use_current_weather wymaga pogody z prognozowanej godziny i nie jest wspierany online")
    if station_id not in art.stations:
        raise UnknownStation(station_id)
    info = art.stations[station_id]
    t = pd.Timestamp(target_hour)
    if t.minute or t.second or t.microsecond:
        raise InvalidRequest("target_hour musi być pełną godziną")
    first_hour = pd.Timestamp(info["first_hour"])
    if t < first_hour:
        raise InvalidRequest(f"Stacja {station_id} działa w danych od {first_hour}, a prognozowana godzina jest wcześniejsza")
    n, nw = len(recent_departures), len(recent_weather)
    required = max(168 * int(cfg["features"]["same_hour_weeks"]), max(cfg["features"]["lags"]), max(cfg["features"]["rolling_windows"]))
    if required > MIN_HISTORY_HOURS:
        raise InvalidRequest(f"Konfiguracja cech wymaga historii {required} godzin, więcej niż wspiera API ({MIN_HISTORY_HOURS})")
    if not MIN_HISTORY_HOURS <= n <= MAX_HISTORY_HOURS:
        raise InvalidRequest(f"Historia odjazdów ma mieć od {MIN_HISTORY_HOURS} do {MAX_HISTORY_HOURS} godzin, jest {n}")
    if nw < MIN_WEATHER_HOURS:
        raise InvalidRequest(f"Historia pogody ma mieć co najmniej {MIN_WEATHER_HOURS} godzin, jest {nw}")

    one_hour = pd.Timedelta(hours=1)
    hours = pd.date_range(end=t - one_hour, periods=n, freq="h").append(pd.DatetimeIndex([t]))
    counts = [np.nan if v is None else float(v) for v in recent_departures] + [0.0]  # 0 dla godziny prognozowanej jest nieużywane
    panel = pd.DataFrame({"station_id": station_id, "hour": hours, "departures": counts, "split": "online"})

    weather = pd.DataFrame({"hour": hours})
    for column in WEATHER_SHORT:
        weather[column] = np.nan
    start = len(hours) - 1 - nw  # pogoda dotyczy ostatnich `nw` godzin przed prognozowaną
    for column in WEATHER_SHORT:
        weather.loc[start : start + nw - 1, column] = [float(w[column]) for w in recent_weather]

    stations = pd.DataFrame({"station_id": [station_id], "lat": [info["lat"]], "lng": [info["lng"]]})
    years = sorted({int(y) for y in hours.year.unique()})
    table, _ = build_features(panel, stations, weather, holiday_table(cfg, years), cfg)

    row = table[table["hour"] == t].copy()
    # cechy zależne od całej historii stacji w danych treningowych, a nie od okna z zapytania
    row["days_since_first_obs"] = (t - first_hour).total_seconds() / 86400
    row["station_code"] = np.int16(info["station_code"])
    return row[art.meta["feature_names"]].reset_index(drop=True)


def predict_one(art: Artifacts, station_id: str, target_hour, recent_departures: list, recent_weather: list[dict]) -> dict:
    """Prognoza średniej i kwantyla popytu dla jednej stacji i godziny."""
    X = online_features(art, station_id, target_hour, recent_departures, recent_weather)
    mean = max(float(art.model.predict(X)[0]), 0.0)
    quantile = max(float(art.model_quantile.predict(X)[0]), 0.0)
    return {
        "forecast_mean": mean,
        "forecast_quantile": quantile,
        "quantile": art.meta["quantile"],
        "missing_features": [c for c in X.columns if X[c].isna().any()],
    }