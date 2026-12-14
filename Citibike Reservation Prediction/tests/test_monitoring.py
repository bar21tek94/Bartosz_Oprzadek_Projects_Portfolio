"""Testy monitoringu: test KS, odniesienie z tego samego miesiąca rok wcześniej, statusy, błąd standaryzowany i rekomendacja."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src import monitoring
from src.utils import read_json, write_json

MON = {
    "features": ["lag_1", "roll_mean_24", "temp_lag1"],
    "current_from": "2025-07-01",
    "ks_stat_threshold": 0.10,
    "strong_ks_stat_threshold": 0.25,
    "ks_p_threshold": 0.01,
    "min_flagged_features": 2,
    "max_sample": 50_000,
    "performance": {"max_standardized_mae_increase": 0.25, "min_improvement_vs_baseline_pct": 10},
    "retrain_after_consecutive_alert_months": 2,
}
MODERATE, STRONG = 1.2, 3.0  # przesunięcie cech o ok. 0,4 i 1,0 odchylenia standardowego (KS ok. 0,16 i 0,38)


def test_ks_detects_a_shift_but_not_the_same_distribution():
    rng = np.random.default_rng(0)
    same = monitoring.ks_compare(rng.normal(10, 3, 5000), rng.normal(10, 3, 5000), 0.10, 0.01)
    shifted = monitoring.ks_compare(rng.normal(10, 3, 5000), rng.normal(12, 3, 5000), 0.10, 0.01)
    assert same["drift"] is False and same["ks"] < 0.05
    assert shifted["drift"] is True and shifted["ks"] > 0.2
    assert monitoring.ks_compare(np.arange(10), np.arange(10), 0.1, 0.01)["drift"] is False  # za mało danych


def test_large_samples_have_tiny_p_values_so_the_ks_statistic_threshold_decides():
    """Przy ogromnej liczbie wierszy nawet mikroskopijna różnica daje p ~ 0; o dryfie musi decydować wielkość efektu."""
    rng = np.random.default_rng(1)
    tiny_shift = monitoring.ks_compare(rng.normal(10, 3, 200_000), rng.normal(10.05, 3, 200_000), 0.10, 0.01, max_n=200_000)
    assert tiny_shift["p_value"] < 0.01 and tiny_shift["ks"] < 0.05 and tiny_shift["drift"] is False


def make_frame(drift_from: str | None = None, shift: float = STRONG, seed: int = 0, stations: int = 5) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    hours = pd.date_range("2024-06-01", "2025-09-30 23:00", freq="h").repeat(stations)  # kilka stacji na godzinę = więcej wierszy
    frame = pd.DataFrame({"hour": hours})
    for feature in MON["features"]:
        frame[feature] = rng.normal(10, 3, len(hours))
    if drift_from:
        late = frame["hour"] >= pd.Timestamp(drift_from)
        for feature in MON["features"]:
            frame.loc[late, feature] += shift
    return frame


def test_reference_is_the_same_calendar_month_one_year_earlier():
    frame = make_frame()
    table = monitoring.monthly_drift(frame, MON["features"], MON)
    assert set(table["month"]) == {"2025-07", "2025-08", "2025-09"}
    row = table[(table["month"] == "2025-08") & (table["feature"] == "lag_1")].iloc[0]
    assert row["reference_month"] == "2024-08"
    n_aug_2024 = int(((frame["hour"] >= "2024-08-01") & (frame["hour"] < "2024-09-01")).sum())
    assert row["n_ref"] == n_aug_2024 and not table["drift"].any()  # bez dryfu żadna cecha nie ma alarmu


def test_moderate_and_strong_drift_are_told_apart():
    moderate = monitoring.monthly_drift(make_frame(drift_from="2025-08-01", shift=MODERATE), MON["features"], MON)
    strong = monitoring.monthly_drift(make_frame(drift_from="2025-08-01", shift=STRONG), MON["features"], MON)
    aug_m, aug_s = moderate[moderate["month"] == "2025-08"], strong[strong["month"] == "2025-08"]
    assert aug_m["drift"].all() and not aug_m["strong_drift"].any()  # umiarkowany: dryf, ale nie silny
    assert aug_s["drift"].all() and aug_s["strong_drift"].all()  # silny: oba progi przekroczone
    assert moderate[moderate["month"] == "2025-07"]["drift"].sum() == 0  # przed zmianą nic się nie dzieje


def test_performance_alerts_for_error_growth_and_lost_advantage():
    rng = np.random.default_rng(2)
    hours = pd.date_range("2025-07-01", "2025-09-30 23:00", freq="h")
    y = rng.poisson(10, len(hours)).astype(float)
    base = y + rng.normal(0, 4, len(hours))
    model = y + rng.normal(0, 2, len(hours))  # model wyraźnie lepszy od baseline'u
    worse = hours >= "2025-09-01"
    model[worse] = y[worse] + rng.normal(0, 8, worse.sum())  # we wrześniu błąd modelu rośnie ponad baseline
    preds = pd.DataFrame({"hour": hours, "departures": y, "pred_model": model, "pred_baseline": base})
    out = monitoring.performance_by_month(preds, MON, {"standardized_mae": 0.5}).set_index("month")
    assert not out.loc["2025-07", "performance_alert"] and not out.loc["2025-08", "performance_alert"]
    assert out.loc["2025-09", "alert_error_growth"] and out.loc["2025-09", "alert_advantage_lost"]


def test_standardized_error_does_not_false_alarm_when_demand_simply_falls():
    """Idealny model ma błąd względny rosnący przy niskim popycie (zima). Błąd standaryzowany takiego fałszywego alarmu nie daje."""
    rng = np.random.default_rng(3)
    july = pd.date_range("2025-07-01", "2025-07-31 23:00", freq="h").repeat(20)
    winter = pd.date_range("2025-12-01", "2025-12-31 23:00", freq="h").repeat(20)

    def preds(hours, mu):
        y = rng.poisson(mu, len(hours)).astype(float)
        return pd.DataFrame({"hour": hours, "departures": y, "pred_model": float(mu), "pred_baseline": mu + rng.normal(0, 3, len(hours))})

    data = pd.concat([preds(july, 12.0), preds(winter, 5.0)], ignore_index=True)  # model zna prawdziwą średnią w obu miesiącach
    out = monitoring.performance_by_month(data, MON, {"standardized_mae": 0.8 * 1.0}).set_index("month")
    july_row, dec_row = out.loc["2025-07"], out.loc["2025-12"]
    assert dec_row["relative_mae"] > 1.25 * july_row["relative_mae"]  # stara miara ("błąd względny") zrobiłaby tu fałszywy alarm
    assert abs(dec_row["standardized_mae"] - july_row["standardized_mae"]) < 0.08 and not dec_row["performance_alert"]


def test_month_status_and_recommendation_need_consecutive_alarms_for_retraining():
    assert monitoring.month_status(False, False, False) == "ok"
    assert monitoring.month_status(True, False, False) == "uwaga"  # sam umiarkowany dryf = wczesne ostrzeżenie
    assert monitoring.month_status(True, True, False) == "alarm" and monitoring.month_status(False, False, True) == "alarm"

    def months(*statuses):
        return [{"alert": s == "alarm", "drift_attention": s in ("uwaga", "alarm")} for s in statuses]

    assert monitoring.recommend(months("ok", "ok", "ok"), 2) == "ok"
    assert monitoring.recommend(months("uwaga", "uwaga", "uwaga"), 2) == "watch"  # dryf bez spadku jakości to nie retrening
    assert monitoring.recommend(months("alarm", "ok", "alarm"), 2) == "watch"  # alarmy nie są kolejne
    assert monitoring.recommend(months("ok", "alarm", "alarm"), 2) == "retrain"
    assert monitoring.recommend(months("alarm"), 2) == "watch"  # za krótka historia na rekomendację retreningu


def write_project(tmp_path, drift_shift: float | None, degrade: bool) -> dict:
    processed, reports = tmp_path / "processed", tmp_path / "reports"
    processed.mkdir()
    reports.mkdir()
    frame = make_frame(drift_from="2025-08-01" if drift_shift else None, shift=drift_shift or 0.0)
    frame.to_parquet(processed / "features.parquet", index=False)

    rng = np.random.default_rng(5)
    mean = 10 + 3 * np.sin(np.arange(len(frame)) / 24)
    y = rng.poisson(mean).astype(float)
    full = pd.DataFrame({"station_id": "A", "hour": frame["hour"], "departures": y})
    full["pred_baseline"] = y + rng.normal(0, 4, len(y))
    full["pred_model"] = y + rng.normal(0, 2, len(y))
    if degrade:  # po sierpniu model gubi przewagę
        late = (full["hour"] >= "2025-08-01").to_numpy()
        full.loc[late, "pred_model"] = y[late] + rng.normal(0, 7, late.sum())
    full[full["hour"] < "2025-07-01"].tail(2000).to_parquet(processed / "valid_predictions.parquet", index=False)
    full[full["hour"] >= "2025-07-01"].to_parquet(processed / "test_predictions.parquet", index=False)
    write_json(reports / "model_selection.json", {"candidates": {"lightgbm": {"valid": {"mae": 1.6}}}})
    return {"project": {"random_state": 42}, "paths": {"processed_dir": str(processed), "reports_dir": str(reports)}, "monitoring": MON}


def test_monitoring_end_to_end_ok_without_drift(tmp_path):
    report = monitoring.run_monitoring(write_project(tmp_path, drift_shift=None, degrade=False))
    assert report["recommendation"] == "ok" and report["plan"] is None
    assert all(m["status"] == "ok" for m in report["months"])
    assert report["null_check_ks_two_random_halves"] < 0.1  # dwie losowe połowy jednego miesiąca: KS blisko zera
    assert (tmp_path / "reports" / "drift_by_month.csv").exists() and (tmp_path / "reports" / "performance_by_month.csv").exists()


def test_input_drift_alone_gives_a_warning_not_a_retraining_recommendation(tmp_path):
    """Dokładnie sytuacja z pierwszego uruchomienia na prawdziwych danych: wejścia się zmieniły, jakość modelu trzyma."""
    report = monitoring.run_monitoring(write_project(tmp_path, drift_shift=MODERATE, degrade=False))
    by_month = {m["month"]: m for m in report["months"]}
    assert by_month["2025-07"]["status"] == "ok"
    assert by_month["2025-08"]["status"] == "uwaga" and by_month["2025-09"]["status"] == "uwaga"
    assert not by_month["2025-08"]["performance_alert"]
    assert report["recommendation"] == "watch" and report["plan"] is None


def test_strong_drift_with_worse_model_recommends_retraining_after_two_alarm_months(tmp_path):
    report = monitoring.run_monitoring(write_project(tmp_path, drift_shift=STRONG, degrade=True))
    by_month = {m["month"]: m for m in report["months"]}
    assert by_month["2025-07"]["status"] == "ok"
    assert by_month["2025-08"]["status"] == "alarm" and by_month["2025-09"]["status"] == "alarm"
    assert by_month["2025-08"]["drift_alarm"] and by_month["2025-08"]["performance_alert"]
    assert report["recommendation"] == "retrain" and "Plan retreningu" in report["plan"]
    assert read_json(tmp_path / "reports" / "drift_report.json")["recommendation"] == "retrain"