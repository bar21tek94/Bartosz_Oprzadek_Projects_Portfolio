"""Prognoza kwantylowa i koszt decyzji: co zmienia asymetria kosztów (zaniżenie droższe niż zawyżenie).

Zaniżenie prognozy popytu (pusta stacja, utracone przejazdy) kosztuje `under`, zawyżenie (niepotrzebnie
przewieziony rower) kosztuje `over`. Prognoza, która minimalizuje taki koszt, to kwantyl rozkładu popytu
q = under / (under + over). Uczymy więc LightGBM prognozującego kwantyl q i porównujemy koszt z prognozą średniej
oraz z baseline'em. Sprawdzamy też wrażliwość na inne proporcje kosztów i pokrycie (kalibrację) kwantyla.

Uruchomienie: `python -m src.decision` (po `python -m src.select_model`). Tylko zbiory train i valid.
"""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd

from src.config import load_config, parse_args, path_of
from src.features import TARGET
from src.metrics import asymmetric_cost, pinball_loss, quantile_from_costs
from src.models import feature_columns, fit_quietly, make_quantile_model
from src.tune import best_trials, load_split
from src.utils import ensure_dir, get_logger, utc_now_iso, write_json

log = get_logger("decision")


def time_band(hour_of_day: pd.Series) -> np.ndarray:
    return np.select(
        [hour_of_day.isin([7, 8, 9]), hour_of_day.isin([16, 17, 18, 19])],
        ["szczyt poranny", "szczyt popołudniowy"],
        "pozostałe godziny",
    )


def cost_row(y, pred, ratio: float) -> float:
    """Koszt na 1000 godzin stacji dla danej prognozy i proporcji kosztów (zawyżenie = 1)."""
    return round(asymmetric_cost(y, pred, ratio, 1.0) * 1000, 1)


def run_decision(cfg: dict) -> dict:
    m = cfg["modeling"]
    seed, n_jobs = int(cfg["project"]["random_state"]), int(m["n_jobs"])
    main_ratio = float(m["costs"]["under"]) / float(m["costs"]["over"])
    ratios = sorted({round(float(r), 6) for r in cfg["decision"]["sensitivity_ratios"]} | {round(main_ratio, 6)})

    train, valid = load_split(cfg, "train"), load_split(cfg, "valid")
    names = feature_columns(train)
    params = best_trials(cfg, names)["lightgbm"]["params"]
    path = path_of(cfg, "processed_dir") / "valid_predictions.parquet"
    preds = pd.read_parquet(path)
    if not (preds["station_id"].to_numpy() == valid["station_id"].to_numpy()).all() or not (
        preds["hour"].to_numpy() == valid["hour"].to_numpy()
    ).all():
        raise RuntimeError("valid_predictions.parquet ma inną kolejność niż zbiór walidacyjny. Uruchom ponownie select_model.")
    y = valid[TARGET].to_numpy()

    results, main_pred = {}, None
    for r in ratios:
        q = quantile_from_costs(r, 1.0)
        log.info("Kwantyl %.3f (proporcja kosztów %g:1): uczę LightGBM na %d wierszach", q, r, len(train))
        model = fit_quietly(make_quantile_model(params, q, seed, n_jobs), train[names], train[TARGET].to_numpy())
        pred_q = model.predict(valid[names])
        cost_mean, cost_q = cost_row(y, preds["pred_lightgbm"], r), cost_row(y, pred_q, r)
        results[f"{r:g}"] = {
            "quantile": round(q, 4),
            "cost_per_1000_baseline": cost_row(y, preds["pred_baseline"], r),
            "cost_per_1000_mean_model": cost_mean,
            "cost_per_1000_quantile_model": cost_q,
            "saving_quantile_vs_mean_pct": round(100 * (cost_mean - cost_q) / cost_mean, 2),
            "coverage_quantile_model": round(float(np.mean(y <= pred_q)), 4),
            "coverage_mean_model": round(float(np.mean(y <= preds["pred_lightgbm"])), 4),
            "pinball_quantile_model": round(pinball_loss(y, pred_q, q), 4),
            "pinball_mean_model": round(pinball_loss(y, preds["pred_lightgbm"], q), 4),
            "mean_forecast_quantile_model": round(float(np.mean(pred_q)), 3),
            "mean_forecast_mean_model": round(float(np.mean(preds["pred_lightgbm"])), 3),
        }  # fmt: skip
        if abs(r - main_ratio) < 1e-9:
            main_pred = pred_q
            ensure_dir(path_of(cfg, "models_dir") / "candidates")
            joblib.dump(model, path_of(cfg, "models_dir") / "candidates" / "lightgbm_quantile.joblib")

    preds["pred_quantile"] = main_pred
    preds.to_parquet(path, index=False)

    seg = pd.DataFrame(
        {"typ dnia": np.where(valid["is_day_off"] == 1, "dzień wolny", "dzień roboczy"), "pora doby": time_band(valid["hour_of_day"])}
    )
    segments = {}
    for label in seg.columns:
        for value, idx in seg.groupby(label).groups.items():
            ii = np.asarray(idx)
            segments[f"{label}: {value}"] = {
                "coverage_quantile_model": round(float(np.mean(y[ii] <= main_pred[ii])), 4),
                "cost_per_1000_mean_model": cost_row(y[ii], preds["pred_lightgbm"].to_numpy()[ii], main_ratio),
                "cost_per_1000_quantile_model": cost_row(y[ii], main_pred[ii], main_ratio),
            }
    report = {
        "created_utc": utc_now_iso(),
        "main_ratio": main_ratio,
        "main_quantile": round(quantile_from_costs(main_ratio, 1.0), 4),
        "opis": "Koszt = (zaniżenie x proporcja + zawyżenie x 1), średnio na 1000 godzin stacji, zbiór walidacyjny.",
        "by_ratio": results,
        "by_segment_main_ratio": segments,
    }
    write_json(path_of(cfg, "reports_dir") / "decision_valid.json", report)
    return report


def main() -> None:
    args = parse_args("Prognoza kwantylowa i koszt decyzji przy asymetrii kosztów (zbiór walidacyjny).")
    report = run_decision(load_config(args.config))
    main = report["by_ratio"][f"{report['main_ratio']:g}"]
    log.info("Proporcja %g:1, kwantyl %.2f: koszt na 1000 godzin stacji: baseline %.0f, prognoza średniej %.0f, kwantyl %.0f (oszczędność %.1f%%), pokrycie %.1f%%",
             report["main_ratio"], report["main_quantile"], main["cost_per_1000_baseline"], main["cost_per_1000_mean_model"],
             main["cost_per_1000_quantile_model"], main["saving_quantile_vs_mean_pct"], 100 * main["coverage_quantile_model"])


if __name__ == "__main__":
    main()