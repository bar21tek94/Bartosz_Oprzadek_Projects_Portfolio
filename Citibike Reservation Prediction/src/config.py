"""Wczytywanie konfiguracji projektu (YAML) z obsługą klucza `extends`.

Cały projekt czyta parametry z `config/config.yaml`. W kodzie nie ma na stałe wpisanych ścieżek
ani parametrów. Inny plik wskazujemy argumentem `--config` albo zmienną środowiskową CITIBIKE_CONFIG.
"""

from __future__ import annotations

import argparse
import os
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "config" / "config.yaml"
ENV_VAR = "CITIBIKE_CONFIG"


def _deep_merge(base: dict, override: dict) -> dict:
    """Scala słowniki rekurencyjnie: wartości z `override` nadpisują `base`."""
    out = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = deepcopy(value)
    return out


def _resolve_config_path(path: str | Path | None) -> Path:
    candidate = Path(path or os.environ.get(ENV_VAR) or DEFAULT_CONFIG)
    if candidate.is_absolute():
        return candidate
    for base in (Path.cwd(), ROOT):
        if (base / candidate).exists():
            return (base / candidate).resolve()
    raise FileNotFoundError(f"Nie znaleziono pliku konfiguracji: {candidate}")


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """Wczytuje konfigurację. Klucz `extends: plik.yaml` dziedziczy po innym pliku z tego samego katalogu."""
    cfg_path = _resolve_config_path(path)
    with open(cfg_path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    parent = raw.pop("extends", None)
    if parent:
        raw = _deep_merge(load_config(cfg_path.parent / parent), raw)
    raw["_config_file"] = cfg_path.name
    return raw


def path_of(cfg: dict, key: str) -> Path:
    """Zwraca bezwzględną ścieżkę z sekcji `paths` (względne liczymy od katalogu głównego repo)."""
    p = Path(cfg["paths"][key])
    return p if p.is_absolute() else ROOT / p


def parse_args(description: str = "", extra: list[tuple[tuple, dict]] | None = None) -> argparse.Namespace:
    """Wspólny parser argumentów skryptów: `--config` plus argumenty szczególne."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", default=None, help="Ścieżka do pliku konfiguracji.")
    for args, kwargs in extra or []:
        parser.add_argument(*args, **kwargs)
    return parser.parse_args()