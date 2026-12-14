"""Naprawia Makefile po wklejeniu: komendy w celach MUSZĄ zaczynać się znakiem tabulacji, a edytory i strony
internetowe często zamieniają go na spacje (wtedy make zgłasza "missing separator").

Każda linia zaczynająca się od spacji jest w naszym Makefile komendą celu, więc zamieniamy wiodące spacje na jeden TAB.

Uruchomienie: `python scripts/fix_makefile.py` (zmienia plik Makefile w głównym folderze).
"""

from __future__ import annotations

from pathlib import Path

path = Path(__file__).resolve().parents[1] / "Makefile"
lines = path.read_text(encoding="utf-8").splitlines()
fixed, changed = [], 0
for line in lines:
    if line.startswith(" ") and line.strip():
        line, changed = "\t" + line.lstrip(" "), changed + 1
    fixed.append(line)
path.write_text("\n".join(fixed) + "\n", encoding="utf-8", newline="\n")
print(f"Naprawiono {changed} linii w {path.name}.")