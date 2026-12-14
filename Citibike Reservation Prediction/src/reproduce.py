"""Odtwarzalność: czy na innym komputerze dostajemy te same wyniki co w repozytorium.

Wszystkie kroki z `config/config_reproduce.yaml` zapisują wyniki do `reports_reproduction/` i `models_reproduction/`,
więc oficjalne pliki w `reports/` i `models/` oraz blokada testu zostają nietknięte. Ten moduł robi dwie rzeczy:

  `python -m src.reproduce prepare`  kopiuje z oficjalnych raportów log strojenia (tuning_log.csv), żeby nie powtarzać
                                     15 minut strojenia (zapisane próby są wiążące, bo ich odcisk ustawień się zgadza),
  `python -m src.reproduce fingerprint`  zapisuje odcisk ZAWARTOŚCI pogody (reports/weather_fingerprint.json),
                                     bo surowy plik z API różni się za każdym pobraniem metadanymi (np. czasem generowania),
  `python -m src.reproduce compare`  porównuje wyniki oficjalne z odtworzonymi: sumy SHA-256 pobranych plików
                                     i kluczowe metryki oceny końcowej, z tolerancją na drobne różnice numeryczne
                                     między komputerami (liczba wątków, wersja procesora).
Kod wyjścia 0 = zgodne, 1 = różnice.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

import pandas as pd

from src.config import ROOT, load_config, parse_args, path_of
from src.utils import get_logger, read_json, utc_now_iso, write_json

log = get_logger("reproduce")

# (nazwa, ścieżka w test_results.json, dopuszczalna różnica bezwzględna)
METRICS = [
    ("liczba wierszy testu", ["test_rows"], 0),
    ("MAE modelu", ["headline", "model", "mae"], 0.02),
    ("MAE baseline'u", ["headline", "baseline", "mae"], 0.02),
    ("poprawa względem baseline'u (%)", ["headline", "improvement_vs_baseline_pct", "point"], 0.5),
    ("koszt na 1000 godzin: baseline", ["decision", "cost_per_1000_station_hours", "baseline", "point"], 150),
    ("koszt na 1000 godzin: kwantyl", ["decision", "cost_per_1000_station_hours", "quantile_model", "point"], 150),
    ("pokrycie kwantyla", ["decision", "coverage_quantile_model"], 0.01),
]  # fmt: skip


def dig(data: dict, path: list[str]):
    for key in path:
        data = data[key]
    return data


def expected_files(cfg: dict) -> list[str] | None:
    """Pliki, które odtworzenie ma pobrać według configu (archiwa miesięczne i pogoda). None, gdy config nie opisuje danych.

    Oficjalny manifest może zawierać też stare wpisy (np. z przebiegów próbnych), które nie są częścią odtwarzanego
    przebiegu i nie powinny psuć porównania.
    """
    try:
        months = pd.period_range(cfg["data"]["months"]["start"], cfg["data"]["months"]["end"], freq="M")
        names = [cfg["data"]["file_pattern"].format(month=m.strftime("%Y%m")) for m in months]
    except KeyError:
        return None
    if "weather" in cfg:
        from src.external import weather_raw_path

        names.append(weather_raw_path(cfg).name)
    return names


FINGERPRINT_FILE = "weather_fingerprint.json"


def weather_content_fingerprint(raw_path) -> str:
    """Odcisk (SHA-256) samej zawartości pogody: bloku 'hourly' z odpowiedzi API, bez metadanych odpowiedzi.

    Surowy plik JSON z serwisu pogodowego zawiera także dane techniczne (np. czas generowania odpowiedzi), które zmieniają
    się przy każdym pobraniu, więc jego zwykły odcisk nigdy nie zgadza się między komputerami, choć pogoda jest ta sama.
    """
    payload = json.loads(Path(raw_path).read_text(encoding="utf-8"))
    canonical = json.dumps(payload["hourly"], sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def weather_path(cfg: dict) -> Path:
    from src.external import weather_raw_path

    return weather_raw_path(cfg)


def fingerprint(cfg: dict) -> dict:
    """Zapisuje w raportach odcisk zawartości pogody użytej w projekcie (do późniejszego porównania na innym komputerze)."""
    path = weather_path(cfg)
    info = {"file": path.name, "hourly_sha256": weather_content_fingerprint(path), "created_utc": utc_now_iso()}
    write_json(path_of(cfg, "reports_dir") / FINGERPRINT_FILE, info)
    return info


def weather_status(cfg: dict, ref_dir: Path) -> str:
    """Status pliku pogodowego oparty na odcisku zawartości (a nie surowych bajtów)."""
    path = weather_path(cfg)
    official = ref_dir / FINGERPRINT_FILE
    if not official.exists():
        return "nie do porównania (brak odcisku zawartości pogody w oficjalnych raportach; uruchom: python -m src.reproduce fingerprint --config config/config.yaml)"
    ref = read_json(official)
    if ref.get("file") != path.name:
        return "nie do porównania (oficjalny odcisk dotyczy innego pliku pogodowego)"
    if not path.exists():
        return "brak w odtworzeniu"
    return "zgodny (zawartość)" if weather_content_fingerprint(path) == ref["hourly_sha256"] else "RÓŻNY (zawartość)"


def main_config() -> dict:
    return load_config(ROOT / "config" / "config.yaml")


def prepare(cfg: dict, official: dict) -> str:
    """Przygotowuje katalog odtworzenia: kopiuje oficjalny log strojenia i usuwa poprzednią blokadę TESTU ODTWORZENIA.

    Blokada dotyczy wyłącznie katalogu odtworzenia, więc kolejne `make all` może znów policzyć ocenę. Oficjalna blokada
    w reports/ nigdy nie jest ruszana.
    """
    ref_dir, new_dir = path_of(official, "reports_dir"), path_of(cfg, "reports_dir")
    if new_dir == ref_dir:
        return "ten sam katalog raportów co oficjalny, nic do kopiowania"
    src, dst = ref_dir / "tuning_log.csv", new_dir / "tuning_log.csv"
    if not src.exists():
        raise FileNotFoundError(f"Brak {src}. Czy repozytorium zawiera reports/tuning_log.csv?")
    messages = []
    new_dir.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        messages.append("log strojenia już jest")
    else:
        shutil.copyfile(src, dst)
        messages.append(f"skopiowano {src.name}")
    stale_lock = new_dir / "test_evaluation_lock.json"
    if stale_lock.exists():
        stale_lock.unlink()
        messages.append("usunięto blokadę poprzedniego odtworzenia")
    return ", ".join(messages)


def compare(cfg: dict, official: dict) -> dict:
    """Porównuje oficjalne i odtworzone sumy kontrolne danych oraz metryki oceny końcowej."""
    ref_dir, new_dir = path_of(official, "reports_dir"), path_of(cfg, "reports_dir")
    if ref_dir == new_dir:
        raise ValueError("Odtworzenie zapisuje do tego samego katalogu co oficjalne wyniki: użyj config_reproduce.yaml")
    for needed in (ref_dir / "test_results.json", new_dir / "test_results.json"):
        if not needed.exists():
            raise FileNotFoundError(f"Brak pliku {needed}. Uruchom najpierw całą ścieżkę odtworzenia (make all).")

    files = []
    ref_manifest, new_manifest = ref_dir / "data_manifest.json", new_dir / "data_manifest.json"
    if ref_manifest.exists() and new_manifest.exists():
        ref_files, new_files = read_json(ref_manifest)["files"], read_json(new_manifest)["files"]
        names = expected_files(cfg)
        weather_name = weather_path(cfg).name if "weather" in cfg else None
        for name in names if names is not None else sorted(ref_files):
            info, got = ref_files.get(name), new_files.get(name)
            if name == weather_name:
                status = weather_status(cfg, ref_dir)
            elif info is None:
                status = "nie do porównania (brak w oficjalnym manifeście)"
            elif got is None:
                status = "brak w odtworzeniu"
            else:
                status = "zgodny" if got["sha256"] == info["sha256"] else "RÓŻNY"
            files.append({"plik": name, "status": status})

    ref, new = read_json(ref_dir / "test_results.json"), read_json(new_dir / "test_results.json")
    metrics = []
    for label, path, tolerance in METRICS:
        a, b = dig(ref, path), dig(new, path)
        metrics.append({"metryka": label, "oficjalna": a, "odtworzona": b, "roznica": round(b - a, 6), "tolerancja": tolerance, "zgodna": abs(b - a) <= tolerance})

    report = {
        "dane": files,
        "dane_zgodne": all(f["status"].startswith(("zgodny", "nie do porównania")) for f in files) if files else None,
        "metryki": metrics,
        "metryki_zgodne": all(m["zgodna"] for m in metrics),
    }
    write_json(new_dir / "reproduction_check.json", report)
    return report


def main() -> None:
    args = parse_args(
        "Odtwarzalność wyników: przygotowanie i porównanie.",
        extra=[(("action",), {"choices": ["prepare", "compare", "fingerprint"], "help": "prepare, compare albo fingerprint"})],
    )
    cfg, official = load_config(args.config), main_config()
    if args.action == "prepare":
        log.info("Przygotowanie odtworzenia: %s", prepare(cfg, official))
        return
    if args.action == "fingerprint":
        info = fingerprint(cfg)
        log.info("Zapisano odcisk zawartości pogody (%s): %s", info["file"], info["hourly_sha256"][:16] + "...")
        return
    report = compare(cfg, official)
    for f in report["dane"]:
        (log.info if f["status"].startswith(("zgodny", "nie do")) else log.warning)("dane %-45s %s", f["plik"], f["status"])
    for m in report["metryki"]:
        (log.info if m["zgodna"] else log.warning)(
            "%-34s oficjalna %12.4f | odtworzona %12.4f | różnica %9.4f (tolerancja %s) %s",
            m["metryka"], m["oficjalna"], m["odtworzona"], m["roznica"], m["tolerancja"], "OK" if m["zgodna"] else "RÓŻNICA",
        )  # fmt: skip
    ok = report["metryki_zgodne"] and report["dane_zgodne"] is not False
    log.info("WYNIK: %s", "odtworzenie zgodne z wynikami w repozytorium" if ok else "SĄ RÓŻNICE (patrz wyżej)")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()