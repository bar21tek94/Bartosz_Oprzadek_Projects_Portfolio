"""Stacking: meta-model łączący prognozy trzech modeli bazowych (regresja Poissona, LightGBM, sieć MLP).

Meta-model uczy się na prognozach OUT-OF-FOLD: dla każdego bloku walidacji w czasie (z tych samych foldów co przy
strojeniu) modele bazowe uczą się tylko na danych sprzed bloku, a ich prognozy dla bloku trafiają do uczenia
meta-modelu. Dzięki temu meta-model nigdy nie widzi prognoz modeli na danych, na których same się uczyły.

Meta-model to nieujemna regresja liniowa bez wyrazu wolnego (ważona średnia prognoz), więc jest prosty, nie
tworzy ujemnych prognoz, a jego wagi da się zinterpretować.

Uruchomienie: `python -m src.stacking` (po `python -m src.select_model`).
"""

from __future__ import annotations

import time

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from src.config import load_config, parse_args, path_of
from src.cv import subsample, time_folds
from src.features import TARGET
from src.metrics import regression_report
from src.models import feature_columns, fit_quietly, make_model
from src.select_model import choose_model
from src.tune import best_trials, load_split
from src.utils import ensure_dir, get_logger, read_json, utc_now_iso, write_json

log = get_logger("stacking")
BASE_MODELS = ("poisson_glm", "lightgbm", "mlp")


def out_of_fold_predictions(train: pd.DataFrame, best: dict, cfg: dict) -> pd.DataFrame:
    """Prognozy modeli bazowych dla bloków walidacji w czasie (każdy model uczony tylko na danych sprzed bloku)."""
    m = cfg["modeling"]
    seed = int(cfg["project"]["random_state"])
    names = feature_columns(train)
    X, y = train[names], train[TARGET].to_numpy()
    folds = time_folds(train["hour"], int(m["cv"]["n_splits"]), int(m["cv"]["val_days"]))
    frac = float(cfg["stacking"]["oof_sample_frac"])

    parts = []
    for k, (tr, va) in enumerate(folds):
        tr = subsample(tr, frac, seed + k)
        part = train.iloc[va][["station_id", "hour"]].reset_index(drop=True)
        part[TARGET] = y[va]
        part["fold"] = k
        for name in BASE_MODELS:
            t0 = time.perf_counter()
            model = fit_quietly(make_model(name, best[name]["params"], names, seed, int(m["n_jobs"])), X.iloc[tr], y[tr])
            part[f"pred_{name}"] = model.predict(X.iloc[va])
            log.info("fold %d/%d, %s: %d wierszy treningu, %.0f s", k + 1, len(folds), name, len(tr), time.perf_counter() - t0)
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def fit_meta(frame: pd.DataFrame) -> tuple[LinearRegression, dict[str, float]]:
    """Nieujemna regresja liniowa bez wyrazu wolnego na prognozach modeli bazowych."""
    cols = [f"pred_{n}" for n in BASE_MODELS]
    meta = LinearRegression(positive=True, fit_intercept=False).fit(frame[cols].to_numpy(), frame[TARGET].to_numpy())
    return meta, dict(zip(BASE_MODELS, (round(float(w), 4) for w in meta.coef_), strict=True))


def predict_stack(meta: LinearRegression, frame: pd.DataFrame) -> np.ndarray:
    return meta.predict(frame[[f"pred_{n}" for n in BASE_MODELS]].to_numpy())


def run_stacking(cfg: dict) -> dict:
    train = load_split(cfg, "train")
    best = best_trials(cfg, feature_columns(train))
    missing = [n for n in BASE_MODELS if n not in best]
    if missing:
        raise RuntimeError(f"Brak wyników tuningu dla: {missing}. Uruchom najpierw: python -m src.tune")
    processed = path_of(cfg, "processed_dir")
    valid_path = processed / "valid_predictions.parquet"
    if not valid_path.exists():
        raise RuntimeError("Brak valid_predictions.parquet. Uruchom najpierw: python -m src.select_model")

    oof = out_of_fold_predictions(train, best, cfg)
    meta, weights = fit_meta(oof)
    oof["pred_stacking"] = predict_stack(meta, oof)
    oof.to_parquet(processed / "oof_predictions.parquet", index=False)
    oof_mae = {n: regression_report(oof[TARGET], oof[f"pred_{n}"])["mae"] for n in (*BASE_MODELS, "stacking")}

    valid = pd.read_parquet(valid_path)
    valid["pred_stacking"] = predict_stack(meta, valid)
    valid.to_parquet(valid_path, index=False)
    y = valid[TARGET].to_numpy()
    results = {n: regression_report(y, valid[f"pred_{n}"]) for n in (*BASE_MODELS, "stacking")}

    selection = read_json(path_of(cfg, "reports_dir") / "model_selection.json")
    order = [*cfg["modeling"]["selection"]["complexity_order"], "stacking"]
    final = choose_model({n: r["mae"] for n, r in results.items()}, float(cfg["modeling"]["selection"]["tie_tolerance"]), order)
    best_single = min(BASE_MODELS, key=lambda n: results[n]["mae"])
    ensure_dir(path_of(cfg, "models_dir") / "candidates")
    joblib.dump(meta, path_of(cfg, "models_dir") / "candidates" / "stacking_meta.joblib")

    report = {
        "created_utc": utc_now_iso(),
        "meta_model": "nieujemna regresja liniowa bez wyrazu wolnego",
        "weights": weights,
        "oof_rows": int(len(oof)),
        "oof_mae": oof_mae,
        "valid": results,
        "best_single_model": best_single,
        "improvement_vs_best_single_pct": round(100 * (results[best_single]["mae"] - results["stacking"]["mae"]) / results[best_single]["mae"], 2),
        "improvement_vs_baseline_pct": round(100 * (selection["baseline"]["valid_mae"] - results["stacking"]["mae"]) / selection["baseline"]["valid_mae"], 2),
        "rule": {"tie_tolerance": cfg["modeling"]["selection"]["tie_tolerance"], "complexity_order": order},
        "selected_final": final,
    }  # fmt: skip
    write_json(path_of(cfg, "reports_dir") / "stacking.json", report)
    return report


def main() -> None:
    args = parse_args("Stacking trzech modeli bazowych na prognozach out-of-fold.")
    report = run_stacking(load_config(args.config))
    log.info("Wagi meta-modelu: %s", report["weights"])
    log.info("MAE na walidacji: %s", {n: r["mae"] for n, r in report["valid"].items()})
    log.info("Stacking vs najlepszy pojedynczy model (%s): %+.2f%% | model końcowy wg reguły: %s",
             report["best_single_model"], report["improvement_vs_best_single_pct"], report["selected_final"])


if __name__ == "__main__":
    main()