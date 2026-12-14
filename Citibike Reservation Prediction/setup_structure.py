from pathlib import Path

DIRS = [
    "config", "data/raw", "data/interim", "data/processed", "data/external", "docs",
    "logs", "models", "notebooks", "reports/figures", "src", "tests", "api",
]
for d in DIRS:
    Path(d).mkdir(parents=True, exist_ok=True)
for d in ["data/raw", "data/interim", "data/processed", "data/external", "logs", "reports/figures"]:
    (Path(d) / ".gitkeep").touch()
for d in ["src", "tests", "api"]:
    (Path(d) / "__init__.py").touch()
print("Struktura gotowa")