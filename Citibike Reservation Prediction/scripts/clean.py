"""Sprzątanie plików generowanych (bezpieczne: nie rusza oficjalnych wyników, modeli ani pobranych archiwów).

`python scripts/clean.py`         usuwa pamięć podręczną, katalogi odtworzenia i próby (reports_reproduction, models_reproduction, *_smoke),
`python scripts/clean.py --data`  dodatkowo usuwa data/interim i data/processed (do ponownego policzenia; data/raw zostaje).
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ALWAYS = ["reports_reproduction", "models_reproduction", "reports_smoke", ".pytest_cache"]
DATA = ["data/interim", "data/processed", "data/external"]


def remove(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path, ignore_errors=True)
        print(f"usunieto {path.relative_to(ROOT)}")


def main() -> None:
    targets = [ROOT / name for name in ALWAYS]
    targets += [p for p in (ROOT / "data").glob("smoke_*") if p.is_dir()]
    targets += [p for p in ROOT.rglob("__pycache__") if ".venv" not in p.parts]
    if "--data" in sys.argv:
        targets += [ROOT / name for name in DATA]
    for target in targets:
        remove(target)
    print("gotowe")


if __name__ == "__main__":
    main()