"""Drugie źródło danych: pogoda godzinowa (Open-Meteo) i kalendarz świąt (pakiet `holidays`).

Uruchomienie: `python -m src.external`. Pogoda jest pobierana kodem, surowa odpowiedź zapisywana w
data/raw/, a jej suma SHA-256 trafia do manifestu. Weryfikuj aktualne warunki użycia i nazwy parametrów
API w dokumentacji Open-Meteo (atrybucja w README).
"""

from __future__ import annotations

import json
import urllib.parse
import urllib.request

import holidays
import pandas as pd

from src.config import load_config, parse_args, path_of
from src.prepare_data import month_list
from src.utils import ensure_dir, get_logger, register_file

log = get_logger("external")


def weather_url(cfg: dict) -> str:
    """Adres zapytania o godzinową pogodę dla całego okresu danych (czas lokalny Nowego Jorku)."""
    months = month_list(cfg)
    start = pd.Period(months[0], freq="M").start_time.date()
    end = pd.Period(months[-1], freq="M").end_time.date()
    w = cfg["weather"]
    query = urllib.parse.urlencode(
        {
            "latitude": w["latitude"],
            "longitude": w["longitude"],
            "start_date": start.isoformat(),
            "end_date": end.isoformat(),
            "hourly": ",".join(w["hourly"]),
            "timezone": cfg["data"]["timezone"],
        }
    )
    return f"{w['api_url']}?{query}"


def parse_weather(payload: dict) -> pd.DataFrame:
    """Zamienia odpowiedź API na tabelę: godzina + zmienne pogodowe. Braki zostają jako NaN."""
    hourly = payload["hourly"]
    df = pd.DataFrame(hourly)
    df["hour"] = pd.to_datetime(df.pop("time")).astype("datetime64[ns]")
    cols = ["hour"] + [c for c in df.columns if c != "hour"]
    return df[cols].sort_values("hour").reset_index(drop=True)


def download_weather(cfg: dict, accept_changed: bool = False) -> pd.DataFrame:
    raw_dir = ensure_dir(path_of(cfg, "raw_dir"))
    raw_path = raw_dir / cfg["weather"]["raw_file"]
    url = weather_url(cfg)
    if not raw_path.exists():
        log.info("Pobieram pogodę: %s", url)
        request = urllib.request.Request(url, headers={"User-Agent": "citibike-demand-forecast/1.0"})
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                body = response.read()
        except OSError as exc:
            raise RuntimeError(f"Nie udało się pobrać pogody ({exc}). Sprawdź adres i parametry API.") from exc
        raw_path.write_bytes(body)
    register_file(cfg, raw_path, url, accept_changed=accept_changed)
    weather = parse_weather(json.loads(raw_path.read_text(encoding="utf-8")))
    out = ensure_dir(path_of(cfg, "external_dir")) / "weather_hourly.parquet"
    weather.to_parquet(out, index=False)
    log.info("Pogoda: %d godzin, zapisano %s", len(weather), out.name)
    return weather


def build_holidays(cfg: dict) -> pd.DataFrame:
    """Tabela świąt (data, nazwa) dla kraju i stanu z configu, w zakresie lat danych."""
    months = month_list(cfg)
    years = range(int(months[0][:4]), int(months[-1][:4]) + 1)
    h = cfg["holidays"]
    cal = holidays.country_holidays(h["country"], subdiv=h.get("subdiv"), years=years)
    df = pd.DataFrame({"date": pd.to_datetime(list(cal.keys())), "holiday": list(cal.values())})
    df = df.sort_values("date").reset_index(drop=True)
    out = ensure_dir(path_of(cfg, "external_dir")) / "holidays.parquet"
    df.to_parquet(out, index=False)
    log.info("Święta: %d dat, zapisano %s", len(df), out.name)
    return df


def main() -> None:
    args = parse_args(
        "Pobiera pogodę (Open-Meteo) i buduje tabelę świąt.",
        extra=[(("--accept-changed-files",), {"action": "store_true"})],
    )
    cfg = load_config(args.config)
    download_weather(cfg, accept_changed=args.accept_changed_files)
    build_holidays(cfg)


if __name__ == "__main__":
    main()