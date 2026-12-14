"""Inżynieria cech dla prognozy popytu: wszystkie cechy liczone WYŁĄCZNIE z przeszłości.

Prognozujemy liczbę odjazdów ze stacji w godzinie t. Cechy dla wiersza (stacja, t) mogą używać tylko
informacji znanych przed godziną t: popytu z godzin t-1, t-2, ..., pogody z godziny t-1 i wcześniejszych
oraz kalendarza (znanego z góry). Dzięki temu nie ma wycieku z przyszłości.

Opóźnienia liczymy po CZASIE, a nie po numerze wiersza: przerwy w danych (zmiana czasu, stacja
otwarta później) dają braki (NaN), a nie przesunięte wartości z niewłaściwej godziny.

Uruchomienie: `python -m src.features` (próba: `--config config/config_smoke.yaml`).
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from src.config import load_config, parse_args, path_of
from src.utils import ensure_dir, get_logger, write_json

log = get_logger("features")

TARGET = "departures"
ID_COLUMNS = ["station_id", "hour", "split"]
WEATHER_SHORT = {"temperature_2m": "temp", "precipitation": "precip", "wind_speed_10m": "wind"}


# --------------------------------------------------------------------------- kalendarz
def calendar_features(hours: pd.Series, holiday_dates: pd.DatetimeIndex) -> dict[str, np.ndarray]:
    """Cechy kalendarzowe (znane z góry, więc nie ma ryzyka wycieku)."""
    dt = hours.dt
    hod = dt.hour.to_numpy()
    dow = dt.day_of_week.to_numpy()
    doy = dt.day_of_year.to_numpy()
    is_weekend = (dow >= 5).astype("int8")
    is_holiday = dt.normalize().isin(holiday_dates).to_numpy().astype("int8")
    return {
        "hour_of_day": hod.astype("int8"),
        "day_of_week": dow.astype("int8"),
        "is_weekend": is_weekend,
        "month": dt.month.to_numpy().astype("int8"),
        "day_of_year": doy.astype("int16"),
        "hour_sin": np.sin(2 * np.pi * hod / 24),
        "hour_cos": np.cos(2 * np.pi * hod / 24),
        "doy_sin": np.sin(2 * np.pi * doy / 365.25),
        "doy_cos": np.cos(2 * np.pi * doy / 365.25),
        "is_holiday": is_holiday,
        "is_day_off": np.maximum(is_weekend, is_holiday),  # wniosek z EDA: święta zachowują się jak weekend
    }


# --------------------------------------------------------------------------- historia popytu
def _wide_demand(panel: pd.DataFrame) -> pd.DataFrame:
    """Tabela godzina x stacja na pełnej osi godzin (luki = NaN), do opóźnień liczonych po czasie."""
    wide = panel.pivot(index="hour", columns="station_id", values=TARGET).astype("float64")
    return wide.reindex(pd.date_range(wide.index.min(), wide.index.max(), freq="h"))


def _take(matrix: pd.DataFrame, panel: pd.DataFrame) -> np.ndarray:
    """Wartości z tabeli godzina x stacja dla kolejnych wierszy panelu."""
    rows = matrix.index.get_indexer(panel["hour"])
    cols = matrix.columns.get_indexer(panel["station_id"])
    return matrix.to_numpy()[rows, cols]


def demand_features(panel: pd.DataFrame, fcfg: dict) -> dict[str, np.ndarray]:
    """Opóźnienia, średnie kroczące i średnia z tej samej godziny w poprzednich tygodniach."""
    wide = _wide_demand(panel)
    out: dict[str, np.ndarray] = {}
    for lag in fcfg["lags"]:
        out[f"lag_{lag}"] = _take(wide.shift(lag), panel)

    past = wide.shift(1)  # średnie kroczące nie widzą bieżącej godziny
    for window in fcfg["rolling_windows"]:
        out[f"roll_mean_{window}"] = _take(past.rolling(window, min_periods=max(1, window // 2)).mean(), panel)

    weeks = int(fcfg["same_hour_weeks"])
    stack = np.stack([wide.shift(168 * k).to_numpy() for k in range(1, weeks + 1)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean = np.nanmean(stack, axis=0)
    mean[np.sum(~np.isnan(stack), axis=0) < 2] = np.nan  # wymagamy co najmniej 2 tygodni historii
    same = pd.DataFrame(mean, index=wide.index, columns=wide.columns)
    out[f"same_hour_mean_{weeks}w"] = _take(same, panel)

    short, long = fcfg["ratio_windows"]
    out[f"level_ratio_{short}_{long}"] = (out[f"roll_mean_{short}"] + 1.0) / (out[f"roll_mean_{long}"] + 1.0)
    return out

# --------------------------------------------------------------------------- pogoda
def weather_features(panel: pd.DataFrame, weather: pd.DataFrame, use_current: bool) -> dict[str, np.ndarray]:
    """Pogoda z przeszłości względem godziny t (godzina t-1 i wcześniejsze).

    Z `use_current=True` dodajemy też pogodę z godziny t. To "idealna prognoza pogody", więc wynik
    jest zawyżony. Traktuj to wyłącznie jako eksperyment i opisz w README.
    """
    w = weather.drop_duplicates("hour").set_index("hour").sort_index()
    missing = [c for c in WEATHER_SHORT if c not in w.columns]
    if missing:
        raise ValueError(f"W pliku pogody brakuje kolumn: {missing}")
    w = w.reindex(pd.date_range(w.index.min(), w.index.max(), freq="h")).ffill(limit=3)

    max_missing_share = 0.01  # tolerujemy najwyżej 1% godzin panelu bez pogody
    covered = float(panel["hour"].isin(w.index).mean())
    if covered < 1 - max_missing_share:
        raise ValueError(
            f"Pogoda pokrywa tylko {covered:.1%} godzin panelu (pogoda: {w.index.min()} - {w.index.max()}, "
            f"panel: {panel['hour'].min()} - {panel['hour'].max()}). Uruchom ponownie: python -m src.external"
        )
    temp, precip, wind = (w[c] for c in WEATHER_SHORT)

    series = {
        "temp_lag1": temp.shift(1),
        "precip_lag1": precip.shift(1),
        "wind_lag1": wind.shift(1),
        "precip_sum_3h": precip.shift(1).rolling(3, min_periods=3).sum(),
        "precip_sum_24h": precip.shift(1).rolling(24, min_periods=18).sum(),
        "temp_mean_24h": temp.shift(1).rolling(24, min_periods=18).mean(),
    }
    if use_current:
        series.update({"temp_now": temp, "precip_now": precip, "wind_now": wind})
    return {name: s.reindex(panel["hour"]).to_numpy() for name, s in series.items()}

# --------------------------------------------------------------------------- stacje
def _haversine_km(lat, lng, center_lat, center_lng):
    lat, lng = np.radians(lat.astype(float)), np.radians(lng.astype(float))
    c_lat, c_lng = np.radians(center_lat), np.radians(center_lng)
    a = np.sin((lat - c_lat) / 2) ** 2 + np.cos(lat) * np.cos(c_lat) * np.sin((lng - c_lng) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def station_features(panel: pd.DataFrame, stations: pd.DataFrame, center: dict) -> dict[str, np.ndarray]:
    """Cechy stacji: położenie, odległość od centrum, "wiek" w danych i kod stacji."""
    info = stations.set_index("station_id")
    lat = panel["station_id"].map(info["lat"]).to_numpy(dtype=float)
    lng = panel["station_id"].map(info["lng"]).to_numpy(dtype=float)
    first_hour = panel.groupby("station_id")["hour"].transform("min")
    codes = pd.Categorical(panel["station_id"], categories=sorted(panel["station_id"].unique())).codes
    return {
        "lat": lat,
        "lng": lng,
        "dist_center_km": _haversine_km(lat, lng, center["lat"], center["lng"]),
        "days_since_first_obs": (panel["hour"] - first_hour).dt.total_seconds().to_numpy() / 86400,
        "station_code": codes.astype("int16"),
    }


# --------------------------------------------------------------------------- całość
def build_features(
    panel: pd.DataFrame,
    stations: pd.DataFrame,
    weather: pd.DataFrame,
    holidays_df: pd.DataFrame,
    cfg: dict,
) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Zwraca tabelę (kolumny identyfikujące, cel i cechy) oraz słownik grup cech."""
    fcfg = cfg["features"]
    panel = panel.sort_values(["station_id", "hour"]).reset_index(drop=True)
    holiday_dates = pd.DatetimeIndex(pd.to_datetime(holidays_df["date"]).dt.normalize().unique())

    groups = {
        "kalendarz": calendar_features(panel["hour"], holiday_dates),
        "historia_popytu": demand_features(panel, fcfg),
        "pogoda_z_przeszlosci": weather_features(panel, weather, bool(fcfg["use_current_weather"])),
        "stacja": station_features(panel, stations, fcfg["city_center"]),
    }
    feats = pd.DataFrame({name: values for g in groups.values() for name, values in g.items()})
    out = pd.concat([panel[ID_COLUMNS + [TARGET]].reset_index(drop=True), feats], axis=1)
    return out, {g: list(v) for g, v in groups.items()}


def main() -> None:
    args = parse_args("Buduje cechy (tylko z przeszłości) z panelu stacja x godzina.")
    cfg = load_config(args.config)
    processed, external = path_of(cfg, "processed_dir"), path_of(cfg, "external_dir")
    panel = pd.read_parquet(processed / "panel.parquet")
    stations = pd.read_parquet(processed / "stations.parquet")
    weather = pd.read_parquet(external / "weather_hourly.parquet")
    holidays_df = pd.read_parquet(external / "holidays.parquet")

    table, groups = build_features(panel, stations, weather, holidays_df, cfg)
    names = [c for g in groups.values() for c in g]
    if len(names) < int(cfg["data"]["min_features"]):
        raise ValueError(f"Za mało cech: {len(names)} < {cfg['data']['min_features']}")

    ensure_dir(processed)
    table.to_parquet(processed / "features.parquet", index=False)
    nan_share = {
        split: table.loc[table["split"] == split, names].isna().mean().round(4).to_dict()
        for split in ("train", "valid", "test")
    }
    write_json(
        path_of(cfg, "reports_dir") / "feature_report.json",
        {"n_features": len(names), "groups": groups, "nan_share_by_split": nan_share,
         "use_current_weather": bool(cfg["features"]["use_current_weather"])},
    )
    log.info("Zapisano %d wierszy i %d cech: %s", len(table), len(names), {g: len(v) for g, v in groups.items()})


if __name__ == "__main__":
    main()