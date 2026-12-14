"""Testy odtwarzalności: kopiowanie logu strojenia i porównanie wyników oficjalnych z odtworzonymi."""

from __future__ import annotations

import copy
import json
import pytest

from src import reproduce
from src.utils import read_json, write_json

RESULTS = {
    "test_rows": 653875,
    "headline": {"model": {"mae": 3.1162}, "baseline": {"mae": 4.1734}, "improvement_vs_baseline_pct": {"point": 25.33}},
    "decision": {
        "cost_per_1000_station_hours": {"baseline": {"point": 7617.3}, "quantile_model": {"point": 5287.7}},
        "coverage_quantile_model": 0.7480,
    },
}
MANIFEST = {"files": {"202401-citibike-tripdata.zip": {"sha256": "aaa"}, "202402-citibike-tripdata.zip": {"sha256": "bbb"}}}


def make_cfgs(tmp_path):
    official = {"paths": {"reports_dir": str(tmp_path / "reports")}}
    repro = {"paths": {"reports_dir": str(tmp_path / "reports_reproduction")}}
    for cfg in (official, repro):
        write_json(tmp_path / cfg["paths"]["reports_dir"] / "test_results.json", copy.deepcopy(RESULTS))
        write_json(tmp_path / cfg["paths"]["reports_dir"] / "data_manifest.json", copy.deepcopy(MANIFEST))
    return official, repro


def test_prepare_copies_the_tuning_log_once_and_skips_when_directories_coincide(tmp_path):
    official, repro = make_cfgs(tmp_path)
    (tmp_path / "reports" / "tuning_log.csv").write_text("model,trial_id\nlightgbm,abc\n", encoding="utf-8")
    assert "skopiowano" in reproduce.prepare(repro, official)
    assert (tmp_path / "reports_reproduction" / "tuning_log.csv").read_text(encoding="utf-8").startswith("model,trial_id")
    assert "już jest" in reproduce.prepare(repro, official)  # drugi raz nie nadpisuje
    assert "ten sam katalog" in reproduce.prepare(official, official)
    with pytest.raises(FileNotFoundError):
        (tmp_path / "reports" / "tuning_log.csv").unlink()
        (tmp_path / "reports_reproduction" / "tuning_log.csv").unlink()
        reproduce.prepare(repro, official)


def test_compare_accepts_identical_results_and_small_numerical_differences(tmp_path):
    official, repro = make_cfgs(tmp_path)
    report = reproduce.compare(repro, official)
    assert report["metryki_zgodne"] and report["dane_zgodne"] is True

    slightly_different = copy.deepcopy(RESULTS)
    slightly_different["headline"]["model"]["mae"] += 0.01  # różnica poniżej tolerancji 0,02
    write_json(tmp_path / "reports_reproduction" / "test_results.json", slightly_different)
    assert reproduce.compare(repro, official)["metryki_zgodne"]
    assert read_json(tmp_path / "reports_reproduction" / "reproduction_check.json")["metryki_zgodne"] is True


def test_compare_flags_a_real_metric_difference(tmp_path):
    official, repro = make_cfgs(tmp_path)
    different = copy.deepcopy(RESULTS)
    different["headline"]["model"]["mae"] += 0.30
    write_json(tmp_path / "reports_reproduction" / "test_results.json", different)
    report = reproduce.compare(repro, official)
    bad = [m["metryka"] for m in report["metryki"] if not m["zgodna"]]
    assert not report["metryki_zgodne"] and bad == ["MAE modelu"]


def test_compare_flags_changed_or_missing_downloaded_files(tmp_path):
    official, repro = make_cfgs(tmp_path)
    changed = copy.deepcopy(MANIFEST)
    changed["files"]["202401-citibike-tripdata.zip"]["sha256"] = "zzz"  # dostawca zmienił plik
    del changed["files"]["202402-citibike-tripdata.zip"]
    write_json(tmp_path / "reports_reproduction" / "data_manifest.json", changed)
    report = reproduce.compare(repro, official)
    statuses = {f["plik"]: f["status"] for f in report["dane"]}
    assert statuses == {"202401-citibike-tripdata.zip": "RÓŻNY", "202402-citibike-tripdata.zip": "brak w odtworzeniu"}
    assert report["dane_zgodne"] is False and report["metryki_zgodne"] is True


def test_compare_refuses_the_official_directory_and_missing_results(tmp_path):
    official, repro = make_cfgs(tmp_path)
    with pytest.raises(ValueError, match="config_reproduce"):
        reproduce.compare(official, official)  # nie wolno porównywać wyników z samymi sobą
    (tmp_path / "reports_reproduction" / "test_results.json").unlink()
    with pytest.raises(FileNotFoundError, match="make all"):
        reproduce.compare(repro, official)


def test_prepare_clears_only_the_reproduction_lock_never_the_official_one(tmp_path):
    official, repro = make_cfgs(tmp_path)
    (tmp_path / "reports" / "tuning_log.csv").write_text("x\n", encoding="utf-8")
    write_json(tmp_path / "reports" / "test_evaluation_lock.json", {"used_utc": "2026-11-18T12:30:47Z"})
    write_json(tmp_path / "reports_reproduction" / "test_evaluation_lock.json", {"used_utc": "2026-12-01T10:00:00Z"})
    message = reproduce.prepare(repro, official)
    assert "usunięto blokadę poprzedniego odtworzenia" in message
    assert not (tmp_path / "reports_reproduction" / "test_evaluation_lock.json").exists()
    assert (tmp_path / "reports" / "test_evaluation_lock.json").exists()  # oficjalna blokada zostaje
    reproduce.prepare(official, official)  # próba "odtworzenia" w oficjalnym katalogu niczego nie kasuje
    assert (tmp_path / "reports" / "test_evaluation_lock.json").exists()


def test_compare_ignores_stale_manifest_entries_that_are_not_part_of_the_config(tmp_path):
    """Oficjalny manifest ma stare wpisy (np. z przebiegu próbnego), a porównujemy tylko pliki z configu."""
    official, repro = make_cfgs(tmp_path)
    data = {"data": {"file_pattern": "{month}-citibike-tripdata.zip", "months": {"start": "2024-01", "end": "2024-02"}}}
    official.update(data)
    repro.update(data)
    stale = copy.deepcopy(MANIFEST)
    stale["files"]["weather_open_meteo.json"] = {"sha256": "stary_plik_sprzed_poprawki"}
    write_json(tmp_path / "reports" / "data_manifest.json", stale)
    report = reproduce.compare(repro, official)
    assert [f["plik"] for f in report["dane"]] == ["202401-citibike-tripdata.zip", "202402-citibike-tripdata.zip"]
    assert report["dane_zgodne"] is True

    data3 = {"data": {"file_pattern": "{month}-citibike-tripdata.zip", "months": {"start": "2024-01", "end": "2024-03"}}}
    repro.update(data3)  # config prosi o miesiąc, którego nie ma w oficjalnym manifeście
    statuses = {f["plik"]: f["status"] for f in reproduce.compare(repro, official)["dane"]}
    assert statuses["202403-citibike-tripdata.zip"].startswith("nie do porównania")



def raw_weather(tmp_path, name: str, temperatures, generation_ms: float):
    """Surowy plik pogodowy: blok 'hourly' z danymi oraz metadane odpowiedzi API (czas generowania zmienia się przy każdym pobraniu)."""
    payload = {
        "latitude": 40.7, "longitude": -74.0, "generationtime_ms": generation_ms,
        "hourly": {"time": ["2024-01-01T00:00", "2024-01-01T01:00"], "temperature_2m": list(temperatures)},
    }  # fmt: skip
    (tmp_path / "raw").mkdir(exist_ok=True)
    path = tmp_path / "raw" / name
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_weather_fingerprint_ignores_response_metadata_but_detects_changed_values(tmp_path):
    a = raw_weather(tmp_path, "a.json", [1.0, 2.0], generation_ms=0.12)
    b = raw_weather(tmp_path, "b.json", [1.0, 2.0], generation_ms=9.87)  # inny czas generowania, te same dane
    c = raw_weather(tmp_path, "c.json", [1.0, 2.5], generation_ms=0.12)  # zmieniona wartość pogody
    assert a.read_bytes() != b.read_bytes()
    assert reproduce.weather_content_fingerprint(a) == reproduce.weather_content_fingerprint(b)
    assert reproduce.weather_content_fingerprint(a) != reproduce.weather_content_fingerprint(c)


def weather_cfgs(tmp_path):
    official, repro = make_cfgs(tmp_path)
    shared = {
        "data": {"file_pattern": "{month}-citibike-tripdata.zip", "months": {"start": "2024-01", "end": "2024-02"}},
        "weather": {"raw_file": "weather_open_meteo.json"},
    }
    for cfg in (official, repro):
        cfg.update(copy.deepcopy(shared))
        cfg["paths"]["raw_dir"] = str(tmp_path / "raw")
    name = "weather_open_meteo_2024-01-01_2024-02-29.json"
    return official, repro, name


def test_compare_checks_weather_by_content_not_by_raw_bytes(tmp_path):
    """Dokładnie sytuacja z prawdziwego odtworzenia: surowy plik różni się bajtami (metadane), a pogoda jest ta sama."""
    official, repro, name = weather_cfgs(tmp_path)
    path = raw_weather(tmp_path, name, [1.0, 2.0], generation_ms=0.12)
    write_json(tmp_path / "reports" / "weather_fingerprint.json", {"file": name, "hourly_sha256": reproduce.weather_content_fingerprint(path)})
    for reports, sha in (("reports", "oficjalny_hash"), ("reports_reproduction", "inny_hash_surowego_pliku")):
        manifest = copy.deepcopy(MANIFEST)
        manifest["files"][name] = {"sha256": sha}
        write_json(tmp_path / reports / "data_manifest.json", manifest)
    path = raw_weather(tmp_path, name, [1.0, 2.0], generation_ms=7.77)  # nowe pobranie: te same dane, inne metadane

    report = reproduce.compare(repro, official)
    statuses = {f["plik"]: f["status"] for f in report["dane"]}
    assert statuses[name] == "zgodny (zawartość)" and report["dane_zgodne"] is True

    raw_weather(tmp_path, name, [1.0, 9.9], generation_ms=7.77)  # prawdziwa zmiana pogody musi zostać wykryta
    report = reproduce.compare(repro, official)
    assert {f["plik"]: f["status"] for f in report["dane"]}[name] == "RÓŻNY (zawartość)" and report["dane_zgodne"] is False


def test_compare_does_not_fail_when_the_official_weather_fingerprint_is_missing(tmp_path):
    official, repro, name = weather_cfgs(tmp_path)
    raw_weather(tmp_path, name, [1.0, 2.0], generation_ms=0.12)
    report = reproduce.compare(repro, official)  # brak reports/weather_fingerprint.json
    status = {f["plik"]: f["status"] for f in report["dane"]}[name]
    assert status.startswith("nie do porównania") and report["dane_zgodne"] is True

    info = reproduce.fingerprint(official)  # zapis odcisku w oficjalnym katalogu
    assert info["file"] == name and (tmp_path / "reports" / "weather_fingerprint.json").exists()
    assert {f["plik"]: f["status"] for f in reproduce.compare(repro, official)["dane"]}[name] == "zgodny (zawartość)"