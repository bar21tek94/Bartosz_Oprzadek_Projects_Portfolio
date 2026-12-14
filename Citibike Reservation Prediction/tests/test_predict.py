"""Testy prognozy online: cechy liczone z historii w zapytaniu muszą być IDENTYCZNE z cechami z treningu."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.features import build_features
from src.models import feature_columns, fit_quietly, make_model, make_quantile_model
from src.predict import MIN_HISTORY_HOURS, Artifacts, InvalidRequest, UnknownStation, holiday_table, online_features, predict_one
from tests.test_features import FCFG, make_inputs

PARAMS = {"n_estimators": 30, "learning_rate": 0.1, "num_leaves": 7, "min_child_samples": 5, "subsample": 0.9, "colsample_bytree": 0.8, "reg_lambda": 0.0}


@pytest.fixture(scope="module")
def online_env():
    """Dane treningowe (140 dni, 2 stacje), tabela cech, mały model i artefakty wdrożeniowe."""
    panel, stations, weather, _, _ = make_inputs(days=140)
    rng = np.random.default_rng(3)
    h = panel["hour"]
    panel["departures"] = rng.poisson(np.clip(6 + 5 * np.sin(2 * np.pi * (h.dt.hour - 8) / 24), 0.5, None)).astype("int32")
    cfg = {"features": dict(FCFG), "data": {"min_features": 8}, "holidays": {"country": "US", "subdiv": "NY"}}
    table, _ = build_features(panel, stations, weather, holiday_table(cfg, [2024]), cfg)
    names = feature_columns(table)
    y = table["departures"].to_numpy()
    model = fit_quietly(make_model("lightgbm", PARAMS, names, 42, 1), table[names], y)
    model_q = fit_quietly(make_quantile_model(PARAMS, 0.75, 42, 1), table[names], y)
    info = stations.set_index("station_id")
    station_meta = {
        sid: {
            "lat": float(info.loc[sid, "lat"]), "lng": float(info.loc[sid, "lng"]),
            "station_code": int(table.loc[table["station_id"] == sid, "station_code"].iloc[0]),
            "first_hour": str(panel.loc[panel["station_id"] == sid, "hour"].min()),
        }
        for sid in info.index
    }  # fmt: skip
    meta = {
        "model": "lightgbm", "decision_model": "lightgbm_quantile", "quantile": 0.75, "costs": {"under": 3, "over": 1},
        "trained_on": ["train", "valid"], "training_rows": len(table), "training_hour_min": str(h.min()), "training_hour_max": str(h.max()),
        "feature_names": names, "hyperparameters": PARAMS, "validation_before_refit": None, "model_size_mb": {"mean_model": 0.1},
        "packages": {"lightgbm": "x"}, "created_utc": "2026-01-01T00:00:00Z",
    }  # fmt: skip
    art = Artifacts(cfg=cfg, model=model, model_quantile=model_q, meta=meta, stations=station_meta)
    return {"panel": panel, "weather": weather, "stations": stations, "table": table, "cfg": cfg, "art": art, "names": names}


def history(env, station: str, target: str, n: int = MIN_HISTORY_HOURS) -> list:
    t = pd.Timestamp(target)
    p = env["panel"]
    s = p[(p["station_id"] == station) & (p["hour"] >= t - pd.Timedelta(hours=n)) & (p["hour"] < t)].sort_values("hour")
    assert len(s) == n
    return s["departures"].astype(int).tolist()


def weather_history(env, target: str, n: int = 24) -> list[dict]:
    t = pd.Timestamp(target)
    w = env["weather"]
    s = w[(w["hour"] >= t - pd.Timedelta(hours=n)) & (w["hour"] < t)].sort_values("hour")
    return s[["temperature_2m", "precipitation", "wind_speed_10m"]].to_dict("records")


def training_row(env, station: str, target: str) -> pd.DataFrame:
    t = env["table"]
    return t[(t["station_id"] == station) & (t["hour"] == pd.Timestamp(target))][env["names"]].reset_index(drop=True)


TARGETS = ["2024-08-12 10:00", "2024-08-17 17:00", "2024-07-04 08:00", "2024-09-20 03:00"]  # dzień roboczy, sobota, święto, noc


@pytest.mark.parametrize("target", TARGETS)
@pytest.mark.parametrize("station", ["A", "B"])
def test_online_features_are_identical_to_training_features(online_env, station, target):
    online = online_features(online_env["art"], station, target, history(online_env, station, target), weather_history(online_env, target))
    expected = training_row(online_env, station, target)
    assert list(online.columns) == online_env["names"]
    np.testing.assert_allclose(online.to_numpy(float), expected.to_numpy(float), rtol=1e-9, atol=1e-12, equal_nan=True)


def test_missing_hour_in_history_gives_the_same_missing_features_as_in_training(online_env):
    target, station = "2024-08-12 10:00", "A"
    gap = pd.Timestamp(target) - pd.Timedelta(hours=24)
    panel = online_env["panel"]
    table_gap, _ = build_features(
        panel[~((panel["station_id"] == "A") & (panel["hour"] == gap))], online_env["stations"], online_env["weather"],
        holiday_table(online_env["cfg"], [2024]), online_env["cfg"],
    )  # fmt: skip
    expected = table_gap[(table_gap["station_id"] == station) & (table_gap["hour"] == pd.Timestamp(target))][online_env["names"]].reset_index(drop=True)
    hist = history(online_env, station, target)
    hist[-24] = None  # brak godziny t-24
    online = online_features(online_env["art"], station, target, hist, weather_history(online_env, target))
    assert np.isnan(online["lag_24"].iloc[0])
    np.testing.assert_allclose(online.to_numpy(float), expected.to_numpy(float), rtol=1e-9, atol=1e-12, equal_nan=True)


def test_predict_one_matches_the_model_on_training_features(online_env):
    target, station = "2024-08-12 10:00", "A"
    out = predict_one(online_env["art"], station, target, history(online_env, station, target), weather_history(online_env, target))
    row = training_row(online_env, station, target)
    assert out["forecast_mean"] == pytest.approx(max(float(online_env["art"].model.predict(row)[0]), 0.0))
    assert out["forecast_quantile"] == pytest.approx(max(float(online_env["art"].model_quantile.predict(row)[0]), 0.0))
    assert out["quantile"] == 0.75 and out["missing_features"] == []


def test_online_rejects_unknown_stations_short_history_and_times_before_the_station_existed(online_env):
    art, target = online_env["art"], "2024-08-12 10:00"
    hist, wx = history(online_env, "A", target), weather_history(online_env, target)
    with pytest.raises(UnknownStation):
        online_features(art, "ZZZ", target, hist, wx)
    with pytest.raises(InvalidRequest, match="Historia odjazdów"):
        online_features(art, "A", target, hist[-400:], wx)  # za krótka historia dałaby inne cechy niż w treningu
    with pytest.raises(InvalidRequest, match="Historia pogody"):
        online_features(art, "A", target, hist, wx[-5:])
    with pytest.raises(InvalidRequest, match="pełną godziną"):
        online_features(art, "A", "2024-08-12 10:30", hist, wx)
    with pytest.raises(InvalidRequest, match="działa w danych od"):
        online_features(art, "A", "2024-05-01 10:00", hist, wx)