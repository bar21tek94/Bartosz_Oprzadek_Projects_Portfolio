"""Trening modelu końcowego: LightGBM (prognoza średniej) i LightGBM kwantylowy (prognoza do decyzji).

Modele uczymy od nowa na zbiorach train + valid, z hiperparametrami wybranymi w strojeniu (bez zmian). Zbioru
testowego tu NIE wczytujemy. Do `models/metadata.json` zapisujemy, na czym model się uczył (zakres dat), hash danych,
parametry, wersje pakietów i wyniki z walidacji, a `src.evaluate` na tej podstawie sprawdza, że test nie wyciekł.

Uruchomienie: `python -m src.train` (po tuningu i wyborze modelu).
"""

from __future__ import annotations

import sys
import time
from importlib import metadata as importlib_metadata

import joblib
import pandas as pd

from src.config import load_config, parse_args, path_of
from src.features import TARGET
from src.metrics import quantile_from_costs
from src.models import feature_columns, fit_quietly, make_model, make_quantile_model
from src.tune import best_trials, load_split
from src.utils import ensure_dir, get_logger, read_json, sha256_file, utc_now_iso, write_json

log = get_logger("train")
PACKAGES = ("numpy", "pandas", "scikit-learn", "lightgbm", "joblib", "pyarrow")


def package_versions() -> dict[str, str]:
    versions = {}
    for name in PACKAGES:
        try:
            versions[name] = importlib_metadata.version(name)
        except importlib_metadata.PackageNotFoundError:
            versions[name] = "brak"
    return versions


def run_training(cfg: dict) -> dict:
    final = cfg["final"]
    if final["model"] != "lightgbm" or final["decision_model"] != "lightgbm_quantile":
        raise ValueError("Ten skrypt obsługuje model końcowy 'lightgbm' i 'lightgbm_quantile' (zapisane w config.final)")
    if sorted(final["refit_on"]) != ["train", "valid"]:
        raise ValueError("Model końcowy uczymy wyłącznie na train + valid, nigdy na test")

    m = cfg["modeling"]
    seed, n_jobs = int(cfg["project"]["random_state"]), int(m["n_jobs"])
    train, valid = load_split(cfg, "train"), load_split(cfg, "valid")
    data = pd.concat([train, valid], ignore_index=True)
    names = feature_columns(data)
    tuned = best_trials(cfg, names)["lightgbm"]
    q = quantile_from_costs(float(m["costs"]["under"]), float(m["costs"]["over"]))
    X, y = data[names], data[TARGET].to_numpy()

    log.info("Uczę model prognozy średniej na %d wierszach (train + valid): %s", len(data), tuned["params"])
    t0 = time.perf_counter()
    model = fit_quietly(make_model("lightgbm", tuned["params"], names, seed, n_jobs), X, y)
    fit_mean = time.perf_counter() - t0
    log.info("Uczę model kwantylowy (q = %.2f)", q)
    t0 = time.perf_counter()
    model_q = fit_quietly(make_quantile_model(tuned["params"], q, seed, n_jobs), X, y)
    fit_quantile = time.perf_counter() - t0

    models_dir = ensure_dir(path_of(cfg, "models_dir"))
    joblib.dump(model, models_dir / "model.joblib")
    joblib.dump(model_q, models_dir / "model_quantile.joblib")

    reports = path_of(cfg, "reports_dir")
    selection = read_json(reports / "model_selection.json") if (reports / "model_selection.json").exists() else {}
    info = {
        "created_utc": utc_now_iso(),
        "model": "lightgbm",
        "decision_model": "lightgbm_quantile",
        "quantile": round(q, 4),
        "costs": dict(m["costs"]),
        "hyperparameters": tuned["params"],
        "hyperparameters_cv_mae": tuned["cv_mae_mean"],
        "trained_on": sorted(final["refit_on"]),
        "training_rows": int(len(data)),
        "training_hour_min": str(data["hour"].min()),
        "training_hour_max": str(data["hour"].max()),
        "feature_names": names,
        "random_state": seed,
        "fit_seconds": {"mean_model": round(fit_mean, 1), "quantile_model": round(fit_quantile, 1)},
        "model_size_mb": {
            "mean_model": round((models_dir / "model.joblib").stat().st_size / 1e6, 3),
            "quantile_model": round((models_dir / "model_quantile.joblib").stat().st_size / 1e6, 3),
        },
        "validation_before_refit": selection.get("candidates", {}).get("lightgbm", {}).get("valid"),
        "data_hashes": {
            "features_parquet_sha256": sha256_file(path_of(cfg, "processed_dir") / "features.parquet"),
            "raw_manifest_sha256": sha256_file(reports / "data_manifest.json") if (reports / "data_manifest.json").exists() else None,
        },
        "python": sys.version.split()[0],
        "packages": package_versions(),
        "config_file": cfg.get("_config_file"),
    }
    write_json(models_dir / "metadata.json", info)
    return info


def main() -> None:
    args = parse_args("Uczy model końcowy (LightGBM i LightGBM kwantylowy) na train + valid.")
    info = run_training(load_config(args.config))
    log.info("Zapisano models/model.joblib, models/model_quantile.joblib i models/metadata.json")
    log.info("Wiersze: %d, dane do %s, czas treningu: %s s", info["training_rows"], info["training_hour_max"], info["fit_seconds"])


if __name__ == "__main__":
    main()