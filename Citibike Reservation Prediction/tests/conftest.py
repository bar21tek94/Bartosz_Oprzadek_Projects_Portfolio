"""Wspólne dane syntetyczne do testów: małe archiwa zip w formacie plików Citi Bike.

Testy NIE używają prawdziwych danych Citi Bike (polityka zabrania ich publikowania w repozytorium).
Generator zakłada znany wzorzec, więc znamy "prawdziwą odpowiedź" i możemy sprawdzać liczby.
"""

from __future__ import annotations

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

COLUMNS = [
    "ride_id", "rideable_type", "started_at", "ended_at", "start_station_name", "start_station_id",
    "end_station_name", "end_station_id", "start_lat", "start_lng", "end_lat", "end_lng", "member_casual",
]  # fmt: skip


def make_rides(month: str, stations: dict[str, int], seed: int = 0, per_hour_mean: float = 2.0) -> pd.DataFrame:
    """Losowe przejazdy: stacja ma ruch tylko od godziny `stations[id]` (indeks godziny w miesiącu)."""
    rng = np.random.default_rng(seed)
    start = pd.Timestamp(f"{month[:4]}-{month[4:]}-01")
    n_hours = int(start.days_in_month) * 24
    rows = []
    for sid, first_hour in stations.items():
        for h in range(first_hour, n_hours):
            hour_start = start + pd.Timedelta(hours=h)
            for _ in range(rng.poisson(per_hour_mean)):
                begin = hour_start + pd.Timedelta(seconds=int(rng.integers(0, 3600)))
                rows.append(
                    {
                        "ride_id": f"{sid}-{h}-{len(rows)}",
                        "rideable_type": "classic_bike",
                        "started_at": begin.strftime("%Y-%m-%d %H:%M:%S"),
                        "ended_at": (begin + pd.Timedelta(minutes=10)).strftime("%Y-%m-%d %H:%M:%S"),
                        "start_station_name": f"Stacja {sid}",
                        "start_station_id": sid,
                        "end_station_name": "Inna",
                        "end_station_id": "9999.99",
                        "start_lat": 40.70 + 0.001 * len(sid),
                        "start_lng": -74.00,
                        "end_lat": 40.71,
                        "end_lng": -74.01,
                        "member_casual": "member",
                    }
                )
    return pd.DataFrame(rows, columns=COLUMNS)


def write_zip(path: Path, rides: pd.DataFrame, n_csv: int = 2) -> None:
    """Zapisuje przejazdy jako archiwum z kilkoma plikami CSV (jak w prawdziwych miesiącach)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    parts = np.array_split(np.arange(len(rides)), n_csv)
    with zipfile.ZipFile(path, "w") as zf:
        for i, idx in enumerate(parts):
            zf.writestr(f"{path.stem}_{i + 1}.csv", rides.iloc[idx].to_csv(index=False))
        zf.writestr("__MACOSX/._junk.csv", "to nie jest csv z danymi")


@pytest.fixture
def fake_site(tmp_path: Path) -> dict:
    """Trzy miesiące 'z internetu' (adres file://) i konfiguracja wskazująca na katalogi tymczasowe."""
    site = tmp_path / "site"
    # S1, S2 działają od początku; S3 otwiera się w styczniu 2024 dopiero po 10 dniach.
    layout = {"S1": 0, "S2": 0, "S3": 24 * 10}
    for k, month in enumerate(["202401", "202402", "202403"]):
        stations = {sid: (first if month == "202401" else 0) for sid, first in layout.items()}
        rides = make_rides(month, stations, seed=k)
        if month == "202401":  # brudne wiersze: brak stacji i zły zapis czasu
            dirty = rides.iloc[:2].copy()
            dirty["start_station_id"] = [None, ""]
            bad_time = rides.iloc[2:3].copy()
            bad_time["started_at"] = "nie-data"
            rides = pd.concat([rides, dirty, bad_time], ignore_index=True)
        write_zip(site / f"{month}-citibike-tripdata.zip", rides)
    cfg = {
        "project": {"random_state": 42},
        "paths": {
            "raw_dir": str(tmp_path / "raw"),
            "interim_dir": str(tmp_path / "interim"),
            "processed_dir": str(tmp_path / "processed"),
            "external_dir": str(tmp_path / "external"),
            "reports_dir": str(tmp_path / "reports"),
        },
        "data": {
            "base_url": site.as_uri(),
            "file_pattern": "{month}-citibike-tripdata.zip",
            "months": {"start": "2024-01", "end": "2024-03"},
            "chunksize": 1000,
            "timezone": "America/New_York",
            "min_rows": 1000,
            "split": {"train_end": "2024-02-15", "valid_end": "2024-03-01"},
            "stations": {"top_n": 2, "min_history_days": 14, "edge_days": 7},
        },
    }
    return {"cfg": cfg, "site": site, "layout": layout}