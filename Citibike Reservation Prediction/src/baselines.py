"""Proste modele odniesienia (baseline) dla prognozy popytu na następną godzinę.

Każdy model złożony musi pobić te punkty odniesienia na TYCH SAMYCH danych walidacyjnych.
Zbioru testowego tu nie używamy: jest zamrożony i zostanie użyty raz, na końcu projektu.

Uruchomienie: `python -m src.baselines` (po `python -m src.features`).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import load_config, parse_args, path_of
from src.features import TARGET
from src.metrics import regression_report
from src.utils import get_logger, write_json

log = get_logger("baselines")


class ProfileMean:
    """Średni popyt z TRENINGU dla (stacja, godzina doby, dzień wolny lub roboczy).

    To jedyny baseline z "uczeniem": dopasowujemy go wyłącznie na zbiorze treningowym.
    """

    keys = ["station_id", "hour_of_day", "is_day_off"]

    def fit(self, train: pd.DataFrame) -> ProfileMean:
        self.table_ = train.groupby(self.keys)[TARGET].mean().rename("profile").reset_index()
        self.station_hour_ = (
            train.groupby(["station_id", "hour_of_day"])[TARGET].mean().rename("station_hour").reset_index()
        )
        self.global_mean_ = float(train[TARGET].mean())
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        pred = df[self.keys].merge(self.table_, on=self.keys, how="left")["profile"]
        fallback = df[["station_id", "hour_of_day"]].merge(
            self.station_hour_, on=["station_id", "hour_of_day"], how="left"
        )["station_hour"]
        return pred.fillna(fallback).fillna(self.global_mean_).to_numpy()


def baseline_predictions(train: pd.DataFrame, df: pd.DataFrame, same_hour_col: str) -> tuple[dict, dict]:
    """Prognozy czterech baselines. Braki w prognozach opartych na opóźnieniach (nowe stacje, początek
    danych) uzupełniamy profilem historycznym, żeby wszystkie baseline'y oceniać na tych samych wierszach."""
    profile = ProfileMean().fit(train).predict(df)
    raw = {
        "ostatnia_godzina (lag_1)": df["lag_1"].to_numpy(),
        "ta_sama_godzina_tydzien_temu (lag_168)": df["lag_168"].to_numpy(),
        f"srednia_z_tej_samej_godziny ({same_hour_col})": df[same_hour_col].to_numpy(),
        "profil_historyczny (train)": profile,
    }
    preds, filled = {}, {}
    for name, values in raw.items():
        values = np.asarray(values, dtype=float)
        mask = np.isnan(values)
        preds[name] = np.where(mask, profile, values)
        filled[name] = int(mask.sum())
    return preds, filled


def evaluate_baselines(features: pd.DataFrame, cfg: dict) -> dict:
    """Ocena baselines na zbiorze WALIDACYJNYM (nigdy na teście)."""
    same_hour_col = f"same_hour_mean_{int(cfg['features']['same_hour_weeks'])}w"
    train = features[features["split"] == "train"]
    valid = features[features["split"] == "valid"].reset_index(drop=True)
    preds, filled = baseline_predictions(train, valid, same_hour_col)

    results = {}
    for name, pred in preds.items():
        results[name] = {**regression_report(valid[TARGET], pred), "uzupelniono_profilem": filled[name]}
    best = min(results, key=lambda k: results[k]["mae"])
    return {
        "zbior_oceny": "valid",
        "metryka_wyboru": "mae",
        "najlepszy_baseline": best,
        "wyniki": results,
    }


def main() -> None:
    args = parse_args("Ocenia proste modele odniesienia na zbiorze walidacyjnym.")
    cfg = load_config(args.config)
    features = pd.read_parquet(path_of(cfg, "processed_dir") / "features.parquet")
    report = evaluate_baselines(features, cfg)
    write_json(path_of(cfg, "reports_dir") / "baseline_valid.json", report)
    table = pd.DataFrame(report["wyniki"]).T[["mae", "rmse", "bias", "poisson_deviance", "uzupelniono_profilem"]]
    log.info("Baseline na walidacji (najlepszy wg MAE: %s):\n%s", report["najlepszy_baseline"], table.to_string())


if __name__ == "__main__":
    main()