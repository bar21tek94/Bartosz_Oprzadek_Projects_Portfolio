"""Przykładowe zapytanie do API zbudowane z lokalnych danych (do ręcznego sprawdzenia /predict).

Bierze 672 godziny odjazdów ze stacji i 24 godziny pogody sprzed wybranej godziny. Czyta WYŁĄCZNIE zbiory train i
valid (zbioru testowego nie używa), a wynik zapisuje do data/processed/sample_request.json (katalog nie trafia do
repozytorium). Wypisuje też rzeczywisty popyt z tej godziny, żebyś mógł porównać go z prognozą.

Uruchomienie: `python -m src.sample_request --station 6140.05 --hour "2025-06-15 17:00"`.
"""

from __future__ import annotations

import pandas as pd

from src.config import load_config, parse_args, path_of
from src.predict import MIN_HISTORY_HOURS, MIN_WEATHER_HOURS
from src.utils import get_logger, read_json, write_json

log = get_logger("sample_request")
WEATHER_COLUMNS = ["temperature_2m", "precipitation", "wind_speed_10m"]


def build_sample_request(cfg: dict, station_id: str, target_hour) -> tuple[dict, float | None]:
    """Zwraca (zapytanie dla /predict, rzeczywisty popyt w prognozowanej godzinie albo None)."""
    t = pd.Timestamp(target_hour)
    features = path_of(cfg, "processed_dir") / "features.parquet"
    frame = pd.read_parquet(features, columns=["station_id", "hour", "departures", "split"], filters=[("station_id", "==", station_id)])
    frame = frame[frame["split"] != "test"].set_index("hour")  # zbioru testowego nie używamy
    if frame.empty:
        raise ValueError(f"Brak danych (train/valid) dla stacji {station_id}")
    if t > frame.index.max():
        raise ValueError(f"Godzina {t} jest po ostatniej godzinie zbioru train/valid ({frame.index.max()})")

    hours = pd.date_range(t - pd.Timedelta(hours=MIN_HISTORY_HOURS), t - pd.Timedelta(hours=1), freq="h")
    counts = frame["departures"].reindex(hours)
    weather = pd.read_parquet(path_of(cfg, "external_dir") / "weather_hourly.parquet").set_index("hour")
    wx = weather[WEATHER_COLUMNS].reindex(hours[-MIN_WEATHER_HOURS:])
    if wx.isna().any().any():
        raise ValueError("Brak pogody dla części z 24 godzin przed wybraną godziną")

    payload = {
        "station_id": station_id,
        "target_hour": t.isoformat(),
        "recent_departures": [None if pd.isna(v) else int(v) for v in counts],
        "recent_weather": wx.round(2).to_dict("records"),
    }
    actual = frame["departures"].get(t)
    return payload, None if actual is None else float(actual)


def main() -> None:
    args = parse_args(
        "Buduje przykładowe zapytanie do API z lokalnych danych (train/valid).",
        extra=[
            (("--station",), {"default": None, "help": "Identyfikator stacji (domyślnie pierwsza z models/stations.json)."}),
            (("--hour",), {"default": None, "help": "Prognozowana godzina, np. '2025-06-15 17:00' (domyślnie ostatnia godzina walidacji)."}),
        ],
    )
    cfg = load_config(args.config)
    stations = read_json(path_of(cfg, "models_dir") / "stations.json")
    station = args.station or next(iter(stations))
    if args.hour:
        hour = pd.Timestamp(args.hour)
    else:
        features = path_of(cfg, "processed_dir") / "features.parquet"
        hour = pd.read_parquet(features, columns=["hour", "split"], filters=[("split", "==", "valid")])["hour"].max()
    payload, actual = build_sample_request(cfg, station, hour)
    out = write_json(path_of(cfg, "processed_dir") / "sample_request.json", payload)
    log.info("Zapisano %s (stacja %s, godzina %s)", out, station, hour)
    if actual is not None:
        log.info("Rzeczywisty popyt w tej godzinie: %.0f (porównaj z prognozą z API)", actual)


if __name__ == "__main__":
    main()