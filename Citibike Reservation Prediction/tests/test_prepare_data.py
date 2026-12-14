"""Testy przygotowania danych na danych syntetycznych: liczby, siatka z zerami, podział, wyciek."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src import prepare_data as pdx
from src.utils import ChecksumError, read_json
from tests.conftest import make_rides, write_zip


def test_aggregate_month_counts_and_quality(tmp_path):
    rides = make_rides("202401", {"S1": 0}, seed=1)
    bad = rides.iloc[:1].copy()
    bad["start_station_id"] = None
    rides = pd.concat([rides, bad], ignore_index=True)
    write_zip(tmp_path / "m.zip", rides, n_csv=2)

    counts, stations, quality = pdx.aggregate_month(tmp_path / "m.zip", chunksize=100)

    expected = pd.to_datetime(rides["started_at"]).dt.floor("h")[rides["start_station_id"].notna()].value_counts()
    got = counts.set_index("hour")["departures"].sort_index()
    assert got.sum() == len(rides) - 1  # wiersz bez stacji nie jest liczony
    assert got.loc[expected.index[0]] == expected.iloc[0]
    assert quality["missing_station"] == 1 and quality["csv_files"] == 2  # plik z __MACOSX pominięty
    assert stations.loc[0, "station_id"] == "S1" and stations.loc[0, "coord_n"] > 0


def test_grid_zeros_only_inside_activity_window():
    counts = pd.DataFrame(
        {
            "station_id": ["A", "A", "B"],
            "hour": pd.to_datetime(["2024-01-20 02:00", "2024-01-20 05:00", "2024-01-20 03:00"]),
            "departures": [3, 1, 2],
        }
    )
    # Zakres danych daleko od przejazdów (więcej niż edge_days): okno = pierwszy..ostatni przejazd.
    grid = pdx.build_grid(counts, ["A", "B"], pd.Timestamp("2024-01-01"), pd.Timestamp("2024-02-29 23:00"), 7)
    a = grid[grid["station_id"] == "A"]
    assert a["hour"].min() == pd.Timestamp("2024-01-20 02:00")
    assert a["hour"].max() == pd.Timestamp("2024-01-20 05:00")  # brak zer przed pierwszym i po ostatnim przejeździe
    assert a["departures"].tolist() == [3, 0, 0, 1]  # zera w środku
    assert len(grid[grid["station_id"] == "B"]) == 1


def test_grid_extends_to_data_edges_for_stations_active_at_the_edge():
    counts = pd.DataFrame(
        {
            "station_id": ["A", "A"],
            "hour": pd.to_datetime(["2024-01-02 10:00", "2024-01-30 18:00"]),
            "departures": [1, 1],
        }
    )
    start, end = pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-31 23:00")
    grid = pdx.build_grid(counts, ["A"], start, end, edge_days=7)
    assert grid["hour"].min() == start  # stacja działała na początku zakresu, godziny bez ruchu to zera
    assert grid["hour"].max() == end  # i na końcu zakresu
    assert len(grid) == 31 * 24


def test_select_stations_looks_only_at_train_period():
    cfg = {
        "data": {
            "split": {"train_end": "2024-01-31", "valid_end": "2024-02-15"},
            "stations": {"top_n": 1, "min_history_days": 5},
        }
    }
    counts = pd.DataFrame(
        {
            "station_id": ["TRAIN", "TRAIN", "TESTONLY"],
            "hour": pd.to_datetime(["2024-01-02 10:00", "2024-01-20 10:00", "2024-03-01 10:00"]),
            "departures": [5, 5, 10_000],  # gigantyczny ruch, ale dopiero w teście
        }
    )
    assert pdx.select_stations(counts, cfg) == ["TRAIN"]


def test_drop_dst_hours_removes_nonexistent_and_ambiguous():
    hours = pd.to_datetime(
        ["2024-03-10 01:00", "2024-03-10 02:00", "2024-03-10 03:00", "2024-11-03 00:00", "2024-11-03 01:00"]
    )
    grid = pd.DataFrame({"station_id": "A", "hour": hours, "departures": 1})
    out, removed = pdx.drop_dst_hours(grid, "America/New_York")
    assert removed == 2
    assert pd.Timestamp("2024-03-10 02:00") not in set(out["hour"])  # godzina, której nie było
    assert pd.Timestamp("2024-11-03 01:00") not in set(out["hour"])  # godzina powtórzona


def test_assign_split_is_chronological_and_whole_days():
    cfg = {"data": {"split": {"train_end": "2024-01-02", "valid_end": "2024-01-03"}}}
    grid = pd.DataFrame(
        {
            "station_id": "A",
            "hour": pd.date_range("2024-01-02 22:00", periods=4, freq="h").append(
                pd.date_range("2024-01-03 22:00", periods=4, freq="h")
            ),
            "departures": 0,
        }
    )
    out = pdx.assign_split(grid, cfg)
    assert out.loc[out["hour"] == pd.Timestamp("2024-01-02 23:00"), "split"].iloc[0] == "train"
    assert out.loc[out["hour"] == pd.Timestamp("2024-01-03 00:00"), "split"].iloc[0] == "valid"
    assert out.loc[out["hour"] == pd.Timestamp("2024-01-04 00:00"), "split"].iloc[0] == "test"
    ordered = out.groupby("split")["hour"].agg(["min", "max"])
    assert ordered.loc["train", "max"] < ordered.loc["valid", "min"] < ordered.loc["test", "min"]


def test_prepare_end_to_end_and_checksums(fake_site):
    cfg = fake_site["cfg"]
    report = pdx.prepare(cfg)

    panel = pd.read_parquet(f"{cfg['paths']['processed_dir']}/panel.parquet")
    assert set(panel["split"]) == {"train", "valid", "test"}
    assert report["stations_selected"] == ["S1", "S2"]  # S3 otworzono późno, za krótka historia
    assert panel.duplicated(["station_id", "hour"]).sum() == 0
    assert (panel["departures"] >= 0).all()
    assert report["monthly_quality"]["202401"]["missing_station"] == 2
    assert report["monthly_quality"]["202401"]["bad_timestamp"] == 1
    assert report["dst_hours_removed"] == 2  # 10 marca, godzina 2:00, dla dwóch stacji

    manifest = read_json(f"{cfg['paths']['reports_dir']}/data_manifest.json")
    assert set(manifest["files"]) == {f"2024{m}-citibike-tripdata.zip" for m in ("01", "02", "03")}

    # Ponowny przebieg korzysta z cache i daje ten sam panel.
    again = pdx.prepare(cfg)
    panel2 = pd.read_parquet(f"{cfg['paths']['processed_dir']}/panel.parquet")
    pd.testing.assert_frame_equal(panel, panel2)
    assert again["splits"] == report["splits"]


def test_changed_archive_is_detected(fake_site):
    cfg = fake_site["cfg"]
    pdx.prepare(cfg)
    # Dostawca podmienił plik: zmieniamy zawartość archiwum lokalnej kopii.
    local = next(Path(cfg["paths"]["raw_dir"]).glob("202402-*.zip"))
    write_zip(local, make_rides("202402", {"S1": 0, "S2": 0}, seed=99))
    with pytest.raises(ChecksumError):
        pdx.prepare(cfg)
    pdx.prepare(cfg, accept_changed=True)  # świadoma akceptacja nowej sumy