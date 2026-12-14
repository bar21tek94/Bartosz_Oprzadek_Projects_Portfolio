"""Wyjaśnienie predykcji modelu LightGBM wartościami SHAP (zbiór walidacyjny, losowa próbka).

SHAP rozkłada każdą prognozę na wkłady cech. Dla LightGBM z funkcją Poissona wkłady są w skali logarytmicznej,
czyli działają MNOŻNIKOWO: wkład +0,3 oznacza prognozę większą o ok. 35% (exp(0,3) = 1,35), wkład -0,4 prognozę
mniejszą o ok. 33%. Suma wkładów plus wartość bazowa daje dokładnie logarytm prognozy (sprawdzamy to).

Uruchomienie: `python -m src.explain` (po `python -m src.select_model`).
"""

from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
import shap

from src.config import load_config, parse_args, path_of
from src.features import ID_COLUMNS
from src.models import feature_columns
from src.tune import load_split
from src.utils import ensure_dir, get_logger, utc_now_iso, write_json

log = get_logger("explain")


def feature_group(name: str) -> str:
    if name.startswith(("lag_", "roll_mean_", "same_hour_mean_", "level_ratio_")):
        return "historia popytu"
    if name.startswith(("temp_", "precip_", "wind_")):
        return "pogoda"
    if name in ("lat", "lng", "dist_center_km", "days_since_first_obs", "station_code"):
        return "stacja"
    return "kalendarz"


def explain_model(model, X: pd.DataFrame) -> tuple[np.ndarray, float, float]:
    """Zwraca (wartości SHAP, wartość bazowa, największy błąd addytywności względem surowej prognozy modelu)."""
    transformed = model.named_steps["float32"].transform(X)
    booster = model.named_steps["model"]
    explainer = shap.TreeExplainer(booster)
    values = np.asarray(explainer.shap_values(transformed))
    base = float(np.ravel(explainer.expected_value)[0])
    raw = booster.predict(transformed, raw_score=True)
    return values, base, float(np.max(np.abs(values.sum(axis=1) + base - raw)))


def run_explain(cfg: dict) -> dict:
    valid = load_split(cfg, "valid")
    names = feature_columns(valid)
    model = joblib.load(path_of(cfg, "models_dir") / "candidates" / "lightgbm.joblib")
    n = min(int(cfg["explain"]["sample_size"]), len(valid))
    sample = valid.sample(n, random_state=int(cfg["project"]["random_state"])).reset_index(drop=True)
    log.info("Liczę wartości SHAP dla %d wierszy walidacyjnych", n)
    values, base, max_error = explain_model(model, sample[names])

    shap_frame = pd.DataFrame(values, columns=[f"shap_{c}" for c in names])
    out = pd.concat([sample[[c for c in ID_COLUMNS if c in sample] + names], shap_frame], axis=1)
    out.to_parquet(ensure_dir(path_of(cfg, "processed_dir")) / "shap_valid_sample.parquet", index=False)

    importance = (
        pd.DataFrame({"feature": names, "mean_abs_shap": np.abs(values).mean(axis=0)})
        .assign(group=lambda d: d["feature"].map(feature_group))
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    importance["share_pct"] = (100 * importance["mean_abs_shap"] / importance["mean_abs_shap"].sum()).round(2)
    importance.round(5).to_csv(path_of(cfg, "reports_dir") / "shap_importance.csv", index=False)

    by_group = importance.groupby("group")["share_pct"].sum().round(1).sort_values(ascending=False).to_dict()
    report = {
        "created_utc": utc_now_iso(),
        "sample_rows": n,
        "base_value_log": round(base, 4),
        "additivity_max_error": max_error,
        "importance_share_by_group_pct": by_group,
        "top_features": importance.head(10)[["feature", "share_pct"]].to_dict("records"),
    }
    write_json(path_of(cfg, "reports_dir") / "shap_summary.json", report)
    return report


def main() -> None:
    args = parse_args("Wyjaśnienie predykcji LightGBM wartościami SHAP (walidacja).")
    report = run_explain(load_config(args.config))
    log.info("Błąd addytywności SHAP: %.2e | udział grup: %s", report["additivity_max_error"], report["importance_share_by_group_pct"])
    log.info("Najważniejsze cechy: %s", [(t["feature"], t["share_pct"]) for t in report["top_features"][:5]])


if __name__ == "__main__":
    main()