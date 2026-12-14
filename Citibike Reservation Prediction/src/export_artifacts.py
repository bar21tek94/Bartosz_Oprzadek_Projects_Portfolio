"""Eksport plików potrzebnych do wdrożenia: lista stacji modelu i zależności API z dokładnymi wersjami.

Nie uczy modeli ani nie dotyka zbioru testowego (czyta tylko kolumny identyfikujące stacje i godziny).
  - models/stations.json: dla każdej stacji położenie, kod i pierwsza godzina w danych (cechy zależne od stacji),
  - requirements-api.txt: zależności API z wersjami zapisanymi w models/metadata.json (modele zależą od wersji
    bibliotek), pozostałe pakiety w wersjach z bieżącego środowiska.

Uruchomienie: `python -m src.export_artifacts`.
"""

from __future__ import annotations

from importlib import metadata as importlib_metadata

import pandas as pd

from src.config import ROOT, load_config, parse_args, path_of
from src.utils import get_logger, read_json, write_json

log = get_logger("export_artifacts")
FROM_METADATA = ("numpy", "pandas", "scikit-learn", "lightgbm", "joblib")
FROM_ENVIRONMENT = ("PyYAML", "holidays", "fastapi", "uvicorn")


def export_stations(cfg: dict) -> dict:
    cols = ["station_id", "hour", "lat", "lng", "station_code", "days_since_first_obs"]
    frame = pd.read_parquet(path_of(cfg, "processed_dir") / "features.parquet", columns=cols)
    first = frame.sort_values("hour").groupby("station_id").first()
    first_hour = frame.groupby("station_id")["hour"].min()
    # kontrola spójności: "wiek stacji" w danych treningowych liczono od pierwszej godziny stacji
    age = (frame["hour"] - frame["station_id"].map(first_hour)).dt.total_seconds() / 86400
    if not (age - frame["days_since_first_obs"]).abs().lt(1e-6).all():
        raise RuntimeError("days_since_first_obs w cechach nie zgadza się z pierwszą godziną stacji")
    stations = {
        sid: {
            "lat": float(first.loc[sid, "lat"]), "lng": float(first.loc[sid, "lng"]),
            "station_code": int(first.loc[sid, "station_code"]), "first_hour": str(first_hour[sid]),
        }
        for sid in sorted(first.index)
    }  # fmt: skip
    write_json(path_of(cfg, "models_dir") / "stations.json", stations)
    return stations


def version(package: str) -> str:
    return importlib_metadata.version(package)


def export_requirements(cfg: dict) -> list[str]:
    meta = read_json(path_of(cfg, "models_dir") / "metadata.json")
    lines = [f"{name}=={meta['packages'][name]}" for name in FROM_METADATA if meta["packages"].get(name, "brak") != "brak"]
    lines += [f"{name}=={version(name)}" for name in FROM_ENVIRONMENT]
    (ROOT / "requirements-api.txt").write_text(
        "# Zależności API (python:%s-slim). Modele zależą od wersji bibliotek, więc wersje są przypięte.\n" % ".".join(meta["python"].split(".")[:2])
        + "\n".join(lines)
        + "\n",
        encoding="utf-8",
    )
    return lines


def main() -> None:
    args = parse_args("Eksportuje stations.json i requirements-api.txt na potrzeby wdrożenia.")
    cfg = load_config(args.config)
    stations = export_stations(cfg)
    lines = export_requirements(cfg)
    log.info("Zapisano models/stations.json (%d stacji) i requirements-api.txt (%d pakietów)", len(stations), len(lines))


if __name__ == "__main__":
    main()