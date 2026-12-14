"""Wybór modelu: najlepsze konfiguracje z tuningu dopasowujemy na CAŁYM treningu i oceniamy na WALIDACJI.

Reguła wyboru jest zapisana z góry w config.yaml (modeling.selection): najniższy MAE na walidacji, a jeśli
różnica względem najlepszego jest mniejsza niż `tie_tolerance`, wygrywa prostszy model (kolejność w
`complexity_order`). Zbioru testowego nie wczytujemy: zostaje zamrożony do końcowej oceny.

Uruchomienie: `python -m src.select_model` (po `python -m src.tune`).
"""

from __future__ import annotations

import time

import joblib
import numpy as np
import pandas as pd

from src.baselines import baseline_predictions
from src.config import load_config, parse_args, path_of
from src.features import TARGET
from src.metrics import regression_report
from src.models import feature_columns, fit_quietly, make_model
from src.tune import best_trials, load_split
from src.utils import ensure_dir, get_logger, utc_now_iso, write_json

log = get_logger("select_model")


def choose_model(valid_mae: dict[str, float], tolerance: float, order: list[str]) -> str:
    """Najprostszy model, którego MAE mieści się w tolerancji względem najlepszego."""
    best = min(valid_mae.values())
    threshold = best * (1.0 + tolerance)
    for name in order:
        if name in valid_mae and valid_mae[name] <= threshold:
            return name
    raise ValueError("Żaden model nie spełnia reguły wyboru")


def run_selection(cfg: dict) -> dict:
    m = cfg["modeling"]
    seed = int(cfg["project"]["random_state"])
    train, valid = load_split(cfg, "train"), load_split(cfg, "valid")
    names = feature_columns(train)
    best = best_trials(cfg, names)
    if not best:
        raise RuntimeError("Brak wyników tuningu dla bieżących ustawień. Uruchom najpierw: python -m src.tune")

    order = [n for n in m["selection"]["complexity_order"] if n in best]
    models_dir = ensure_dir(path_of(cfg, "models_dir") / "candidates")
    y_train, y_valid = train[TARGET].to_numpy(), valid[TARGET].to_numpy()

    candidates, predictions = {}, {}
    for name in order:
        log.info("Dopasowuję %s na całym treningu (%d wierszy): %s", name, len(train), best[name]["params"])
        model = make_model(name, best[name]["params"], names, seed, int(m["n_jobs"]))
        t0 = time.perf_counter()
        fit_quietly(model, train[names], y_train)
        fit_seconds = time.perf_counter() - t0
        t1 = time.perf_counter()
        pred = model.predict(valid[names])
        predict_seconds = time.perf_counter() - t1
        path = models_dir / f"{name}.joblib"
        joblib.dump(model, path)
        predictions[name] = pred
        candidates[name] = {
            **best[name],
            "valid": regression_report(y_valid, pred),
            "fit_seconds": round(fit_seconds, 1),
            "predict_seconds_per_100k_rows": round(predict_seconds / len(valid) * 100_000, 3),
            "model_size_mb": round(path.stat().st_size / 1e6, 3),
        }
        log.info("%s: MAE na walidacji %.4f (trening %.0f s)", name, candidates[name]["valid"]["mae"], fit_seconds)

    same_col = f"same_hour_mean_{int(cfg['features']['same_hour_weeks'])}w"
    base_preds, _ = baseline_predictions(train, valid, same_col)
    base_mae = {k: regression_report(y_valid, v)["mae"] for k, v in base_preds.items()}
    base_name = min(base_mae, key=base_mae.get)
    for name, c in candidates.items():
        c["improvement_vs_baseline_pct"] = round(100 * (base_mae[base_name] - c["valid"]["mae"]) / base_mae[base_name], 2)

    valid_mae = {n: c["valid"]["mae"] for n, c in candidates.items()}
    selected = choose_model(valid_mae, float(m["selection"]["tie_tolerance"]), order)
    report = {
        "created_utc": utc_now_iso(),
        "rule": {
            "metric": m["selection"]["metric"],
            "tie_tolerance": m["selection"]["tie_tolerance"],
            "complexity_order": order,
            "opis": "Najniższy MAE na walidacji. Różnica mniejsza niż tie_tolerance względem najlepszego = remis, "
            "wygrywa prostszy model.",
        },
        "baseline": {"name": base_name, "valid_mae": base_mae[base_name]},
        "candidates": candidates,
        "selected": selected,
        "beats_baseline": bool(candidates[selected]["valid"]["mae"] < base_mae[base_name]),
    }
    write_json(path_of(cfg, "reports_dir") / "model_selection.json", report)

    flat = pd.DataFrame(
        [
            {
                "model": n, "cv_mae": c["cv_mae_mean"], "valid_mae": c["valid"]["mae"], "valid_rmse": c["valid"]["rmse"],
                "valid_bias": c["valid"]["bias"], "valid_poisson_deviance": c["valid"]["poisson_deviance"],
                "vs_baseline_pct": c["improvement_vs_baseline_pct"], "fit_seconds": c["fit_seconds"],
                "predict_s_per_100k": c["predict_seconds_per_100k_rows"], "size_mb": c["model_size_mb"],
            }
            for n, c in candidates.items()
        ]
    )  # fmt: skip
    flat.to_csv(path_of(cfg, "reports_dir") / "model_comparison.csv", index=False)

    out = valid[["station_id", "hour", TARGET]].copy()
    for name, pred in predictions.items():
        out[f"pred_{name}"] = pred
    out["pred_baseline"] = base_preds[base_name]
    out.to_parquet(path_of(cfg, "processed_dir") / "valid_predictions.parquet", index=False)
    return report


def main() -> None:
    args = parse_args("Dopasowuje najlepsze konfiguracje na treningu i wybiera model na walidacji.")
    report = run_selection(load_config(args.config))
    log.info("Baseline (%s): MAE %.4f", report["baseline"]["name"], report["baseline"]["valid_mae"])
    log.info("WYBRANY MODEL: %s (pokonuje baseline: %s)", report["selected"], report["beats_baseline"])


if __name__ == "__main__":
    main()