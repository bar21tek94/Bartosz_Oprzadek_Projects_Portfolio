"""Jednorazowa ocena końcowa na zbiorze TESTOWYM.

Zbiór testowy jest zamrożony: model i wszystkie decyzje powstały bez jego użycia. Ten skrypt czyta go po raz pierwszy
i ostatni. Po udanej ocenie zapisuje plik blokady (`reports/test_evaluation_lock.json`); kolejne uruchomienie jest
odrzucane, chyba że podasz `--force`, a wtedy fakt powtórnego użycia testu trafia do blokady (i do README trzeba
go uczciwie opisać). Przed oceną sprawdzamy w `models/metadata.json`, że model uczył się wyłącznie na train + valid
i na danych sprzed testu.

Raport: MAE, RMSE, odchylenie i dewiancja z przedziałami 95% (bootstrap po tygodniach), porównanie z baseline'em na
tym samym teście, koszt decyzji i pokrycie kwantyla, kalibracja, analiza błędów per segment i per stacja.

Uruchomienie: `python -m src.evaluate` (po `python -m src.train`).
"""

from __future__ import annotations

import sys

import joblib
import numpy as np
import pandas as pd

from src.baselines import baseline_predictions
from src.config import load_config, parse_args, path_of
from src.decision import cost_row, time_band
from src.features import TARGET
from src.metrics import pinball_loss, quantile_from_costs, regression_report
from src.tune import load_split
from src.uncertainty import improvement, summarize
from src.utils import get_logger, read_json, sha256_file, utc_now_iso, write_json

log = get_logger("evaluate")
LOCK_NAME = "test_evaluation_lock.json"


class TestSetAlreadyUsed(RuntimeError):
    """Zbiór testowy został już użyty do oceny końcowej."""

    __test__ = False  # to nie jest klasa testowa pytest


def lock_path(cfg: dict):
    return path_of(cfg, "reports_dir") / LOCK_NAME


def check_model_never_saw_the_test_set(cfg: dict, meta: dict) -> None:
    """Sprawdza w metadanych, że model uczył się wyłącznie na train + valid i na danych sprzed testu."""
    if sorted(meta["trained_on"]) != ["train", "valid"]:
        raise RuntimeError(f"Model uczył się na {meta['trained_on']}, a wolno wyłącznie na train + valid")
    hours = pd.read_parquet(
        path_of(cfg, "processed_dir") / "features.parquet", columns=["hour", "split"], filters=[("split", "==", "test")]
    )["hour"]
    if pd.Timestamp(meta["training_hour_max"]) >= hours.min():
        raise RuntimeError("Dane treningowe modelu sięgają zbioru testowego")


def segment_table(frame: pd.DataFrame, seg: np.ndarray) -> pd.DataFrame:
    g = frame.assign(seg=seg).groupby("seg")
    out = pd.DataFrame(
        {
            "n": g.size(),
            "mae_model": g["ae_model"].mean(),
            "mae_baseline": g["ae_base"].mean(),
            "bias_model": g["err_model"].mean(),
            "mean_demand": g["y"].mean(),
        }
    )
    out["improvement_pct"] = 100 * (out["mae_baseline"] - out["mae_model"]) / out["mae_baseline"]
    return out.round(4)


def run_evaluation(cfg: dict, force: bool = False) -> dict:
    lock = lock_path(cfg)
    previous = read_json(lock) if lock.exists() else None
    if previous and not force:
        raise TestSetAlreadyUsed(
            f"Zbiór testowy został już użyty ({previous['used_utc']}). Zasada: test użyty raz. "
            "Jeśli MUSISZ powtórzyć ocenę (np. po awarii), uruchom z --force i opisz to w README."
        )

    models_dir = path_of(cfg, "models_dir")
    meta = read_json(models_dir / "metadata.json")
    check_model_never_saw_the_test_set(cfg, meta)
    m = cfg["modeling"]
    under, over = float(m["costs"]["under"]), float(m["costs"]["over"])
    ratio, q = under / over, quantile_from_costs(under, over)
    names = meta["feature_names"]

    log.info("Wczytuję zbiór testowy (pierwszy i jedyny raz)")
    test = load_split(cfg, "test")
    fit_data = pd.concat([load_split(cfg, "train"), load_split(cfg, "valid")], ignore_index=True)
    y = test[TARGET].to_numpy()

    model = joblib.load(models_dir / "model.joblib")
    model_q = joblib.load(models_dir / "model_quantile.joblib")
    pred_mean, pred_q = model.predict(test[names]), model_q.predict(test[names])
    same_col = f"same_hour_mean_{int(cfg['features']['same_hour_weeks'])}w"
    base_preds, _ = baseline_predictions(fit_data, test, same_col)
    selection_path = path_of(cfg, "reports_dir") / "model_selection.json"
    selection = read_json(selection_path) if selection_path.exists() else {}
    base_name = selection.get("baseline", {}).get("name", next(iter(base_preds)))
    pred_base = base_preds[base_name]

    ae_model, ae_base = np.abs(y - pred_mean), np.abs(y - pred_base)
    weeks = ((test["hour"] - test["hour"].min()).dt.days // int(cfg["uncertainty"]["block_days"])).to_numpy()
    n_boot, seed = int(cfg["uncertainty"]["n_boot"]), int(cfg["project"]["random_state"])

    # --- wynik główny z przedziałami (bootstrap blokowy)
    mae_ci, boot = summarize(pd.DataFrame({"baseline": ae_base, "model": ae_model}), weeks, n_boot, seed)
    point_gain = 100 * (ae_base.mean() - ae_model.mean()) / ae_base.mean()
    headline = {
        "model": {**regression_report(y, pred_mean), "mae_ci95": mae_ci["model"]["ci95"]},
        "baseline": {"name": base_name, **regression_report(y, pred_base), "mae_ci95": mae_ci["baseline"]["ci95"]},
        "improvement_vs_baseline_pct": improvement(boot, ["baseline", "model"], "model", "baseline", point_gain),
    }

    # --- koszt decyzji i pokrycie kwantyla
    cost = pd.DataFrame(
        {
            name: (under * np.maximum(y - p, 0) + over * np.maximum(p - y, 0)) * 1000
            for name, p in (("baseline", pred_base), ("mean_model", pred_mean), ("quantile_model", pred_q))
        }
    )
    cost_ci, cboot = summarize(cost, weeks, n_boot, seed)
    saving_point = 100 * (cost["mean_model"].mean() - cost["quantile_model"].mean()) / cost["mean_model"].mean()
    decision = {
        "ratio": ratio, "quantile": round(q, 4),
        "cost_per_1000_station_hours": cost_ci,
        "saving_quantile_vs_mean_pct": improvement(cboot, list(cost.columns), "quantile_model", "mean_model", saving_point),
        "saving_quantile_vs_baseline_pct": improvement(
            cboot, list(cost.columns), "quantile_model", "baseline", 100 * (cost["baseline"].mean() - cost["quantile_model"].mean()) / cost["baseline"].mean()
        ),
        "coverage_quantile_model": round(float(np.mean(y <= pred_q)), 4),
        "pinball_quantile_model": round(pinball_loss(y, pred_q, q), 4),
        "asymmetric_cost_check_per_1000": cost_row(y, pred_q, ratio),
    }  # fmt: skip

    # --- segmenty
    frame = pd.DataFrame({"y": y, "ae_model": ae_model, "ae_base": ae_base, "err_model": pred_mean - y})
    rain = np.where(test["precip_sum_3h"] >= 1.0, "deszcz", np.where(test["precip_sum_3h"] == 0, "sucho", "pozostałe"))
    segment_defs = {
        "typ dnia": np.where(test["is_day_off"] == 1, "dzień wolny", "dzień roboczy"),
        "pora doby": time_band(test["hour_of_day"]),
        "miesiąc": test["hour"].dt.strftime("%Y-%m").to_numpy(),
        "opady": rain,
    }
    segments = {name: segment_table(frame, seg) for name, seg in segment_defs.items()}
    flat = pd.concat({k: v for k, v in segments.items()}, names=["segment_type", "segment"]).reset_index()
    flat.to_csv(path_of(cfg, "reports_dir") / "test_segments.csv", index=False)

    # --- stacje
    by_station = frame.assign(station_id=test["station_id"].to_numpy()).groupby("station_id").agg(
        n=("y", "size"), mae_model=("ae_model", "mean"), mae_baseline=("ae_base", "mean"), mean_demand=("y", "mean")
    )  # fmt: skip
    by_station["improvement_pct"] = 100 * (by_station["mae_baseline"] - by_station["mae_model"]) / by_station["mae_baseline"]
    by_station.round(4).sort_values("mae_model", ascending=False).to_csv(path_of(cfg, "reports_dir") / "test_stations.csv")
    stations = {
        "n_stations": int(len(by_station)),
        "share_beating_baseline": round(float((by_station["improvement_pct"] > 0).mean()), 4),
        "improvement_pct_quantiles": {k: round(float(by_station["improvement_pct"].quantile(p)), 2) for k, p in (("p10", 0.1), ("median", 0.5), ("p90", 0.9))},
        "worst_by_mae": by_station.sort_values("mae_model", ascending=False).head(5).round(3).reset_index().to_dict("records"),
        "worse_than_baseline": by_station[by_station["improvement_pct"] <= 0].round(3).reset_index().to_dict("records"),
    }  # fmt: skip

    # --- kalibracja
    cal = (
        pd.DataFrame({"pred": pred_mean, "y": y})
        .assign(decile=lambda d: pd.qcut(d["pred"], 10, duplicates="drop", labels=False))
        .groupby("decile")
        .agg(mean_prediction=("pred", "mean"), mean_actual=("y", "mean"))
        .round(3)
        .reset_index()
        .to_dict("records")
    )

    validation = meta.get("validation_before_refit")
    report = {
        "created_utc": utc_now_iso(),
        "forced_repeat": bool(previous),
        "test_rows": int(len(test)),
        "test_period": [str(test["hour"].min()), str(test["hour"].max())],
        "n_blocks": int(len(np.unique(weeks))),
        "model_metadata": {k: meta[k] for k in ("created_utc", "hyperparameters", "trained_on", "training_hour_max", "quantile")},
        "headline": headline,
        "all_baselines_on_test": {n: regression_report(y, p) for n, p in base_preds.items()},
        "decision": decision,
        "segments": {k: v.reset_index().to_dict("records") for k, v in segments.items()},
        "stations": stations,
        "calibration_mean_forecast": cal,
        "validation_reference": {
            "valid_metrics_before_refit": validation,
            "baseline_valid_mae": selection.get("baseline", {}).get("valid_mae"),
        },
    }
    write_json(path_of(cfg, "reports_dir") / "test_results.json", report)
    pd.DataFrame(
        {"station_id": test["station_id"], "hour": test["hour"], "departures": y, "pred_model": pred_mean, "pred_quantile": pred_q, "pred_baseline": pred_base}
    ).to_parquet(path_of(cfg, "processed_dir") / "test_predictions.parquet", index=False)

    write_json(
        lock,
        {
            "used_utc": utc_now_iso(), "forced": bool(previous), "previous_lock": previous, "test_rows": int(len(test)),
            "model_sha256": sha256_file(models_dir / "model.joblib"), "model_metadata_created_utc": meta["created_utc"],
        },
    )  # fmt: skip
    return report


def main() -> None:
    args = parse_args(
        "Jednorazowa ocena końcowa modelu na zbiorze testowym.",
        extra=[(("--force",), {"action": "store_true", "help": "Powtórz ocenę mimo blokady (opisz to w README)."})],
    )
    try:
        report = run_evaluation(load_config(args.config), force=args.force)
    except TestSetAlreadyUsed as exc:
        log.error("%s", exc)
        sys.exit(1)
    h, d = report["headline"], report["decision"]
    log.info("TEST (%s ... %s), %d wierszy", report["test_period"][0][:10], report["test_period"][1][:10], report["test_rows"])
    log.info("MAE modelu %.4f %s, baseline %.4f %s", h["model"]["mae"], h["model"]["mae_ci95"], h["baseline"]["mae"], h["baseline"]["mae_ci95"])
    log.info("Poprawa vs baseline: %.2f%% (przedział 95%%: %s)", h["improvement_vs_baseline_pct"]["point"], h["improvement_vs_baseline_pct"]["ci95"])
    log.info("Koszt na 1000 godzin: baseline %.0f, średnia %.0f, kwantyl %.0f | pokrycie kwantyla %.1f%%",
             d["cost_per_1000_station_hours"]["baseline"]["point"], d["cost_per_1000_station_hours"]["mean_model"]["point"],
             d["cost_per_1000_station_hours"]["quantile_model"]["point"], 100 * d["coverage_quantile_model"])
    log.info("Zapisano blokadę %s: test użyty.", LOCK_NAME)


if __name__ == "__main__":
    main()