"""Drobne narzędzia wspólne dla całego projektu: logi, ziarno, hashe, JSON, manifest danych."""

from __future__ import annotations

import hashlib
import json
import logging
import random
import ssl
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from src.config import path_of


class ChecksumError(RuntimeError):
    """Suma kontrolna pliku nie zgadza się z zapisaną w manifeście."""


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s", "%H:%M:%S")
        )
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


def set_seed(seed: int) -> None:
    """Ustawia ziarno w bibliotece standardowej i w numpy (modele dostają `random_state` jawnie)."""
    random.seed(seed)
    np.random.seed(seed)


def utc_now_iso() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def ssl_context() -> ssl.SSLContext | None:
    """Kontekst SSL oparty na aktualnym zestawie certyfikatów z pakietu certifi (None = domyślny, systemowy).

    Starsze lub nieaktualizowane komputery z Windowsem czasem odrzucają nowe certyfikaty serwisów ("certificate has
    expired", "unable to get local issuer certificate"), bo brakuje im nowych certyfikatów głównych. Pakiet certifi
    ma własny, aktualny zestaw, niezależny od systemu.
    """
    try:
        import certifi
    except ImportError:
        return None
    return ssl.create_default_context(cafile=certifi.where())


def sha256_file(path: str | Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            digest.update(block)
    return digest.hexdigest()


def _json_default(obj: Any) -> Any:
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return None if np.isnan(obj) else float(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    if hasattr(obj, "isoformat"):
        return obj.isoformat()
    raise TypeError(f"Nie umiem zapisać do JSON: {type(obj)}")


def write_json(path: str | Path, obj: Any) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, ensure_ascii=False, default=_json_default)
        fh.write("\n")
    return path


def read_json(path: str | Path) -> Any:
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


# --------------------------------------------------------------------------- manifest pobranych plików
def manifest_path(cfg: dict) -> Path:
    return path_of(cfg, "reports_dir") / "data_manifest.json"


def register_file(cfg: dict, path: Path, url: str, accept_changed: bool = False) -> dict:
    """Zapisuje sumę SHA-256 pobranego pliku w manifeście albo sprawdza ją, jeśli plik już tam jest.

    Dostawca może podmienić plik po czasie, więc bez sumy kontrolnej nie wiadomo, że wyniki się zmieniły.
    """
    mpath = manifest_path(cfg)
    manifest = read_json(mpath) if mpath.exists() else {"files": {}}
    digest = sha256_file(path)
    known = manifest["files"].get(path.name)
    if known and known["sha256"] != digest and not accept_changed:
        raise ChecksumError(
            f"Plik {path.name} ma sumę {digest[:12]}..., a manifest zapisał {known['sha256'][:12]}.... "
            "Plik zmienił się u dostawcy albo się uszkodził. Usuń go i pobierz ponownie "
            "albo uruchom z --accept-changed-files, żeby zapisać nową sumę."
        )
    if not known or known["sha256"] != digest:
        manifest["files"][path.name] = {
            "sha256": digest,
            "bytes": path.stat().st_size,
            "url": url,
            "registered_utc": utc_now_iso(),
        }
        write_json(mpath, manifest)
    return manifest["files"][path.name]