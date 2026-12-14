"""Sprawdza, które kroki etapu 1 zostały wykonane, patrząc na pliki na dysku (bez historii terminala)."""

import sys

from src.config import load_config, path_of

# Domyślnie sprawdzamy przebieg próbny. Pełny przebieg: python check_status.py config/config.yaml
cfg = load_config(sys.argv[1] if len(sys.argv) > 1 else "config/config_smoke.yaml")
raw, interim = path_of(cfg, "raw_dir"), path_of(cfg, "interim_dir")
processed, external = path_of(cfg, "processed_dir"), path_of(cfg, "external_dir")
reports = path_of(cfg, "reports_dir")

import pandas as pd  # noqa: E402

months = [m.strftime("%Y%m") for m in pd.period_range(cfg["data"]["months"]["start"], cfg["data"]["months"]["end"], freq="M")]


def show(label, path):
    if path.exists():
        print(f"  OK   {label:<42} {path.stat().st_size / 1e6:9.1f} MB")
        return True
    print(f"  brak {label}")
    return False


print(f"Konfiguracja: {cfg['_config_file']}, miesiące: {months[0]} ... {months[-1]}\n")
print("1. Pobrane archiwa (data/raw):")
for m in months:
    name = cfg["data"]["file_pattern"].format(month=m)
    show(name, raw / name)
    part = (raw / name).with_suffix(".part")
    if part.exists():
        print(f"  UWAGA niedokończone pobieranie: {part.name} (uruchom polecenie ponownie, nadpisze go)")

print("\n2. Agregaty miesięczne (data/interim):")
done = sum(show(f"{m}_counts.parquet", interim / f"{m}_counts.parquet") for m in months)
print(f"  zagregowano {done} z {len(months)} miesięcy")

print("\n3. Panel i raporty:")
show("panel.parquet", processed / "panel.parquet")
show("data_checks.json", reports / "data_checks.json")
show("data_manifest.json", reports / "data_manifest.json")

print("\n4. Pogoda i święta:")
show(cfg["weather"]["raw_file"], raw / cfg["weather"]["raw_file"])
show("weather_hourly.parquet", external / "weather_hourly.parquet")
show("holidays.parquet", external / "holidays.parquet")