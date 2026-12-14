"""Monitoring po wdrożeniu: dryf cech (test Kolmogorowa-Smirnowa), spadek jakości modelu, alert i rekomendacja retreningu.

Co sprawdzamy, osobno dla każdego miesiąca "nowych" danych (od `monitoring.current_from`):
  1. DRYF CECH. Dla każdej monitorowanej cechy porównujemy jej rozkład w nowym miesiącu z rozkładem w TYM SAMYM
     miesiącu kalendarzowym rok wcześniej. Dzięki temu sezonowość (lato kontra zima) nie jest brana za dryf.
     Mierzymy statystykę KS (największa odległość między dwiema dystrybuantami, od 0 do 1). Samo p-value nic nie
     mówi przy milionach wierszy (zawsze jest bliskie zera), więc o dryfie decyduje WIELKOŚĆ statystyki KS:
     "umiarkowany" dryf (domyślnie powyżej 0,10) i "silny" dryf (powyżej 0,25).
  2. JAKOŚĆ MODELU (gdy znamy już rzeczywisty popyt). Porównujemy błąd standaryzowany (MAE przez pierwiastek ze
     średniego popytu) z poziomem z walidacji oraz przewagę nad baseline'em. Standaryzacja jest potrzebna, bo dla
     liczników nawet idealny model ma błąd względny (MAE przez średni popyt) rosnący, gdy popyt spada, np. zimą.
Status miesiąca: "ok", "uwaga" (umiarkowany dryf wielu cech: wczesne ostrzeżenie) albo "alarm" (silny dryf wielu cech
albo spadek jakości modelu). Dryf samych wejść jeszcze nie oznacza, że model gorzej działa, dlatego retrening
rekomendujemy dopiero po kilku kolejnych miesiącach z alarmem.

Uruchomienie: `python -m src.monitoring` (opcja `--fail-on-alert` kończy program kodem 2, gdy rekomendacja nie jest "ok").
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.config import load_config, parse_args, path_of
from src.features import TARGET
from src.utils import get_logger, read_json, utc_now_iso, write_json

log = get_logger("monitoring")


def ks_compare(reference: np.ndarray, current: np.ndarray, d_threshold: float, p_threshold: float, max_n: int = 200_000, seed: int = 42) -> dict:
    """Test KS dla dwóch próbek. Dryf tylko wtedy, gdy statystyka KS jest duża I p-value małe."""
    rng = np.random.default_rng(seed)
    ref = np.asarray(reference, float)
    cur = np.asarray(current, float)
    ref, cur = ref[~np.isnan(ref)], cur[~np.isnan(cur)]
    n_ref, n_cur = len(ref), len(cur)
    if n_ref < 30 or n_cur < 30:
        return {"ks": None, "p_value": None, "n_ref": n_ref, "n_cur": n_cur, "drift": False, "note": "za mało danych"}
    if n_ref > max_n:
        ref = rng.choice(ref, max_n, replace=False)
    if n_cur > max_n:
        cur = rng.choice(cur, max_n, replace=False)
    result = ks_2samp(ref, cur)
    return {
        "ks": round(float(result.statistic), 4),
        "p_value": float(result.pvalue),
        "n_ref": n_ref,
        "n_cur": n_cur,
        "drift": bool(result.statistic > d_threshold and result.pvalue < p_threshold),
    }


def monthly_drift(frame: pd.DataFrame, features: list[str], mon: dict, seed: int = 42) -> pd.DataFrame:
    """Statystyka KS dla każdej cechy i każdego nowego miesiąca (odniesienie: ten sam miesiąc rok wcześniej)."""
    hours = frame["hour"]
    current_from = pd.Timestamp(mon["current_from"])
    months = sorted(hours[hours >= current_from].dt.to_period("M").unique())
    rows = []
    for month in months:
        cur_mask = (hours >= month.start_time) & (hours <= month.end_time)
        ref_month = month - 12
        ref_mask = (hours >= ref_month.start_time) & (hours <= ref_month.end_time)
        for feature in features:
            res = ks_compare(
                frame.loc[ref_mask, feature].to_numpy(), frame.loc[cur_mask, feature].to_numpy(),
                float(mon["ks_stat_threshold"]), float(mon["ks_p_threshold"]), int(mon["max_sample"]), seed,
            )  # fmt: skip
            strong = bool(res["ks"] is not None and res["ks"] > float(mon["strong_ks_stat_threshold"]) and res["p_value"] < float(mon["ks_p_threshold"]))
            rows.append({"month": str(month), "reference_month": str(ref_month), "feature": feature, **res, "strong_drift": strong})
    return pd.DataFrame(rows)


def performance_by_month(preds: pd.DataFrame, mon: dict, reference: dict) -> pd.DataFrame:
    """Błąd modelu i baseline'u w kolejnych miesiącach oraz alarmy jakości względem poziomu z walidacji.

    Błąd standaryzowany = MAE / pierwiastek ze średniego popytu: dla liczników (rozkład Poissona) taki iloraz nie
    zależy od poziomu popytu, więc nie rośnie sztucznie zimą. Błąd względny (MAE / średni popyt) zostaje tylko informacyjnie.
    """
    month = preds["hour"].dt.to_period("M")
    g = preds.assign(
        month=month.astype(str),
        ae_model=(preds[TARGET] - preds["pred_model"]).abs(),
        ae_base=(preds[TARGET] - preds["pred_baseline"]).abs(),
    ).groupby("month")
    out = pd.DataFrame({"n": g.size(), "mean_demand": g[TARGET].mean(), "mae_model": g["ae_model"].mean(), "mae_baseline": g["ae_base"].mean()})
    out["relative_mae"] = out["mae_model"] / out["mean_demand"]
    out["standardized_mae"] = out["mae_model"] / np.sqrt(out["mean_demand"])
    out["improvement_vs_baseline_pct"] = 100 * (out["mae_baseline"] - out["mae_model"]) / out["mae_baseline"]
    limit = reference["standardized_mae"] * (1 + float(mon["performance"]["max_standardized_mae_increase"]))
    out["alert_error_growth"] = out["standardized_mae"] > limit
    out["alert_advantage_lost"] = out["improvement_vs_baseline_pct"] < float(mon["performance"]["min_improvement_vs_baseline_pct"])
    out["performance_alert"] = out["alert_error_growth"] | out["alert_advantage_lost"]
    return out.reset_index()


def month_status(drift_attention: bool, drift_alarm: bool, performance_alert: bool) -> str:
    """"alarm" przy silnym dryfie albo spadku jakości, "uwaga" przy umiarkowanym dryfie, w pozostałych przypadkach "ok"."""
    if drift_alarm or performance_alert:
        return "alarm"
    return "uwaga" if drift_attention else "ok"


def recommend(months: list[dict], consecutive: int) -> str:
    """"retrain" po `consecutive` alarmach z rzędu na końcu okresu, "watch" przy jakimkolwiek alarmie lub uwadze, w pozostałych przypadkach "ok"."""
    flags = [m["alert"] for m in months]
    if consecutive <= len(flags) and all(flags[-consecutive:]):
        return "retrain"
    return "watch" if any(m["alert"] or m.get("drift_attention", False) for m in months) else "ok"


PLAN = (
    "Plan retreningu: (1) zebrać dane z nowych miesięcy i zweryfikować ich jakość (te same kontrole co w prepare_data); "
    "(2) wydłużyć okno treningowe o nowe miesiące, zachowując podział chronologiczny (nowy zbiór walidacyjny i nowy, "
    "nieużyty wcześniej zbiór testowy); (3) powtórzyć strojenie i wybór modelu według reguły z config.yaml; "
    "(4) porównać nowy model ze starym na tym samym świeżym zbiorze testowym; (5) wdrożyć nowy model tylko wtedy, gdy "
    "jest lepszy, zapisując nową wersję i metadata.json."
)


def run_monitoring(cfg: dict) -> dict:
    mon = cfg["monitoring"]
    processed, reports = path_of(cfg, "processed_dir"), path_of(cfg, "reports_dir")
    features = list(mon["features"])
    frame = pd.read_parquet(processed / "features.parquet", columns=["hour", *features])
    drift = monthly_drift(frame, features, mon, int(cfg["project"]["random_state"]))
    drift.to_csv(reports / "drift_by_month.csv", index=False)

    # sprawdzenie "zerowe": dwie losowe połowy tego samego miesiąca odniesienia nie powinny dawać dużej statystyki KS
    ref_month = pd.Timestamp(mon["current_from"]).to_period("M") - 12
    ref = frame.loc[(frame["hour"] >= ref_month.start_time) & (frame["hour"] <= ref_month.end_time), features[0]].to_numpy()
    half = np.random.default_rng(1).permutation(len(ref))
    null_ks = ks_compare(ref[half[: len(ref) // 2]], ref[half[len(ref) // 2 :]], 1.0, 0.0, int(mon["max_sample"]))["ks"] if len(ref) > 100 else None

    perf = None
    perf_path = processed / "test_predictions.parquet"
    valid_path = processed / "valid_predictions.parquet"
    sel_path = reports / "model_selection.json"
    if perf_path.exists() and valid_path.exists() and sel_path.exists():
        valid = pd.read_parquet(valid_path)
        mae_valid = read_json(sel_path)["candidates"]["lightgbm"]["valid"]["mae"]
        reference = {"mae": mae_valid, "mean_demand": float(valid[TARGET].mean())}
        reference["relative_mae"] = reference["mae"] / reference["mean_demand"]
        reference["standardized_mae"] = reference["mae"] / np.sqrt(reference["mean_demand"])
        preds = pd.read_parquet(perf_path)
        perf = performance_by_month(preds[preds["hour"] >= pd.Timestamp(mon["current_from"])], mon, reference)
        perf.to_csv(reports / "performance_by_month.csv", index=False)
    else:
        reference = None

    months = []
    min_flagged = int(mon["min_flagged_features"])
    for month, grp in drift.groupby("month"):
        flagged = grp.loc[grp["drift"], "feature"].tolist()
        strong = grp.loc[grp["strong_drift"], "feature"].tolist()
        entry = {
            "month": month, "drifting_features": flagged, "strong_drift_features": strong,
            "drift_attention": len(flagged) >= min_flagged, "drift_alarm": len(strong) >= min_flagged,
        }  # fmt: skip
        if perf is not None and month in set(perf["month"]):
            row = perf[perf["month"] == month].iloc[0]
            entry.update(
                {
                    "relative_mae": round(float(row["relative_mae"]), 4),
                    "standardized_mae": round(float(row["standardized_mae"]), 4),
                    "improvement_vs_baseline_pct": round(float(row["improvement_vs_baseline_pct"]), 2),
                    "performance_alert": bool(row["performance_alert"]),
                }
            )
        entry["status"] = month_status(entry["drift_attention"], entry["drift_alarm"], entry.get("performance_alert", False))
        entry["alert"] = entry["status"] == "alarm"
        months.append(entry)

    verdict = recommend(months, int(mon["retrain_after_consecutive_alert_months"])) if months else "ok"
    report = {
        "created_utc": utc_now_iso(),
        "thresholds": {k: mon[k] for k in ("ks_stat_threshold", "strong_ks_stat_threshold", "ks_p_threshold", "min_flagged_features", "performance", "retrain_after_consecutive_alert_months")},
        "reference_performance": reference,
        "null_check_ks_two_random_halves": null_ks,
        "months": months,
        "recommendation": verdict,
        "plan": PLAN if verdict == "retrain" else None,
    }  # fmt: skip
    write_json(reports / "drift_report.json", report)
    return report


def main() -> None:
    args = parse_args(
        "Monitoring dryfu cech (KS) i jakości modelu po wdrożeniu.",
        extra=[(("--fail-on-alert",), {"action": "store_true", "help": "Zakończ kodem 2, gdy rekomendacja jest inna niż ok."})],
    )
    report = run_monitoring(load_config(args.config))
    for m in report["months"]:
        log.info(
            "%s %-6s cechy z dryfem: %d (silny: %d) %s | błąd standaryzowany: %s | przewaga nad baseline'em: %s%%",
            m["month"], m["status"].upper(), len(m["drifting_features"]), len(m["strong_drift_features"]),
            m["drifting_features"][:3], m.get("standardized_mae", "-"), m.get("improvement_vs_baseline_pct", "-"),
        )  # fmt: skip
    verdict = report["recommendation"]
    (log.warning if verdict != "ok" else log.info)("REKOMENDACJA: %s", {"ok": "ok (bez działań)", "watch": "obserwować (dryf cech lub pojedyncze alarmy)", "retrain": "RETRENING"}[verdict])
    if args.fail_on_alert and verdict != "ok":
        sys.exit(2)


if __name__ == "__main__":
    main()