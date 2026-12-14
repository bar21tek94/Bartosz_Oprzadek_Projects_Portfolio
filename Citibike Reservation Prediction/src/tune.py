"""Strojenie hiperparametrów: walidacja krzyżowa w czasie WEWNĄTRZ zbioru treningowego.

Zbiory walidacyjny i testowy nie są tu w ogóle wczytywane. Każda próba (model + hiperparametry) zapisuje się do
`reports/tuning_log.csv` zaraz po zakończeniu, więc:
  - raportujemy WSZYSTKIE próby, a nie tylko najlepszą,
  - przerwany przebieg można wznowić (próby już policzone są pomijane).

Uruchomienie: `python -m src.tune` (opcjonalnie `--models lightgbm` albo `--config config/config_smoke.yaml`).
"""

from __future__ import annotations

import hashlib
import json
import time

import numpy as np
import pandas as pd

from src.config import load_config, parse_args, path_of
from src.cv import subsample, time_folds
from src.features import TARGET
from src.metrics import regression_report
from src.models import MODEL_NAMES, feature_columns, fit_quietly, make_model, sample_params, trial_id
from src.utils import ensure_dir, get_logger, utc_now_iso

log = get_logger("tune")

LOG_COLUMNS = [
    "model", "trial_id", "signature", "params", "mae_mean", "mae_std", "rmse_mean", "poisson_deviance_mean",
    "bias_mean", "mae_folds", "fit_seconds", "n_train_rows_mean", "n_val_rows_mean", "created_utc",
]  # fmt: skip


def load_split(cfg: dict, split: str) -> pd.DataFrame:
    """Wczytuje z pliku cech TYLKO jeden zbiór (filtr na poziomie pliku)."""
    path = path_of(cfg, "processed_dir") / "features.parquet"
    return pd.read_parquet(path, filters=[("split", "==", split)]).reset_index(drop=True)


def tuning_log_path(cfg: dict):
    return path_of(cfg, "reports_dir") / "tuning_log.csv"


def cv_signature(cfg: dict, names: list[str]) -> str:
    """Odcisk ustawień walidacji i cech. Zmiana któregokolwiek unieważnia stare próby w logu."""
    payload = {
        "cv": cfg["modeling"]["cv"],
        "sample_frac": cfg["modeling"]["tuning"]["sample_frac"],
        "seed": cfg["project"]["random_state"],
        "split": cfg["data"]["split"],
        "features": names,
    }
    return hashlib.sha1(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:8]


def read_log(cfg: dict) -> pd.DataFrame:
    path = tuning_log_path(cfg)
    return pd.read_csv(path) if path.exists() else pd.DataFrame(columns=LOG_COLUMNS)


def append_log(cfg: dict, row: dict) -> None:
    path = tuning_log_path(cfg)
    ensure_dir(path.parent)
    pd.DataFrame([row], columns=LOG_COLUMNS).to_csv(path, mode="a", header=not path.exists(), index=False)


def tune_family(name: str, train: pd.DataFrame, cfg: dict) -> int:
    """Przeszukuje hiperparametry jednego modelu. Zwraca liczbę NOWO policzonych prób."""
    if not train["split"].eq("train").all():
        raise AssertionError("Tuning wolno robić wyłącznie na zbiorze treningowym")
    m = cfg["modeling"]
    seed = int(cfg["project"]["random_state"])
    names = feature_columns(train)
    sig = cv_signature(cfg, names)
    existing = read_log(cfg)
    done = set(existing.loc[existing["signature"] == sig, "model"] + "|" + existing.loc[existing["signature"] == sig, "trial_id"])

    folds = time_folds(train["hour"], int(m["cv"]["n_splits"]), int(m["cv"]["val_days"]))
    X, y = train[names], train[TARGET].to_numpy()
    trials = sample_params(m["tuning"]["search_space"][name], int(m["tuning"]["n_trials"][name]), seed)

    new = 0
    for i, params in enumerate(trials, 1):
        tid = trial_id(name, params)
        if f"{name}|{tid}" in done:
            log.info("%s %d/%d: pomijam (już policzone) %s", name, i, len(trials), params)
            continue
        start = time.perf_counter()
        reports, n_train, n_val = [], [], []
        for k, (tr, va) in enumerate(folds):
            tr = subsample(tr, float(m["tuning"]["sample_frac"]), seed + k)
            model = fit_quietly(make_model(name, params, names, seed, int(m["n_jobs"])), X.iloc[tr], y[tr])
            reports.append(regression_report(y[va], model.predict(X.iloc[va])))
            n_train.append(len(tr))
            n_val.append(len(va))
        maes = [r["mae"] for r in reports]
        row = {
            "model": name, "trial_id": tid, "signature": sig, "params": json.dumps(params, sort_keys=True),
            "mae_mean": round(float(np.mean(maes)), 4), "mae_std": round(float(np.std(maes)), 4),
            "rmse_mean": round(float(np.mean([r["rmse"] for r in reports])), 4),
            "poisson_deviance_mean": round(float(np.mean([r["poisson_deviance"] for r in reports])), 4),
            "bias_mean": round(float(np.mean([r["bias"] for r in reports])), 4),
            "mae_folds": json.dumps(maes), "fit_seconds": round(time.perf_counter() - start, 1),
            "n_train_rows_mean": int(np.mean(n_train)), "n_val_rows_mean": int(np.mean(n_val)),
            "created_utc": utc_now_iso(),
        }  # fmt: skip
        append_log(cfg, row)
        new += 1
        log.info("%s %d/%d: MAE CV %.4f (+/- %.4f) w %.0f s, %s", name, i, len(trials), row["mae_mean"], row["mae_std"], row["fit_seconds"], params)
    return new


def best_trials(cfg: dict, names: list[str]) -> dict[str, dict]:
    """Najlepsza próba (najniższy średni MAE w CV) dla każdego modelu, tylko dla bieżących ustawień walidacji."""
    table = read_log(cfg)
    table = table[table["signature"] == cv_signature(cfg, names)]
    best = {}
    for name, group in table.groupby("model"):
        row = group.sort_values(["mae_mean", "fit_seconds"]).iloc[0]
        best[name] = {
            "params": json.loads(row["params"]), "cv_mae_mean": float(row["mae_mean"]), "cv_mae_std": float(row["mae_std"]),
            "trial_id": row["trial_id"], "n_trials": int(len(group)),
        }  # fmt: skip
    return best


def main() -> None:
    args = parse_args(
        "Strojenie hiperparametrów w walidacji krzyżowej w czasie (tylko zbiór treningowy).",
        extra=[(("--models",), {"nargs": "+", "choices": MODEL_NAMES, "default": list(MODEL_NAMES)})],
    )
    cfg = load_config(args.config)
    train = load_split(cfg, "train")
    log.info("Zbiór treningowy: %d wierszy, %d cech", len(train), len(feature_columns(train)))
    for name in args.models:
        new = tune_family(name, train, cfg)
        log.info("%s: nowych prób %d", name, new)
    best = best_trials(cfg, feature_columns(train))
    for name, info in best.items():
        log.info("Najlepszy %s: MAE CV %.4f (+/- %.4f), %s", name, info["cv_mae_mean"], info["cv_mae_std"], info["params"])


if __name__ == "__main__":
    main()