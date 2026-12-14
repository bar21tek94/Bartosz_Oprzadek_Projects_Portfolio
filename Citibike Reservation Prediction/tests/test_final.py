"""Testy etapu 4: trening końcowy bez zbioru testowego, jednorazowa ocena z blokadą, zawartość raportu."""

from __future__ import annotations

import copy
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src import evaluate, select_model, train, tune
from src.models import MODEL_NAMES
from src.utils import read_json, write_json
from tests.test_modeling import SEARCH_SPACE, synthetic_features


def make_project(tmp_path: Path, absurd_test: bool = False) -> dict:
    """Mały projekt (140 dni, 2 stacje): 70 dni train, 35 valid, 35 test. Opcjonalnie absurdalne wartości w teście."""
    table = synthetic_features(days=140)
    hours = table["hour"]
    start = hours.min()
    table["split"] = np.select(
        [hours >= start + pd.Timedelta(days=105), hours >= start + pd.Timedelta(days=70)], ["test", "valid"], "train"
    )
    if absurd_test:
        table.loc[table["split"] == "test", "departures"] = 1_000_000
    processed = tmp_path / "processed"
    processed.mkdir()
    table.to_parquet(processed / "features.parquet", index=False)
    return {
        "project": {"random_state": 42},
        "paths": {"reports_dir": str(tmp_path / "reports"), "models_dir": str(tmp_path / "models"), "processed_dir": str(processed)},
        "data": {"split": {"train_end": "x", "valid_end": "y"}},
        "features": {"same_hour_weeks": 4},
        "modeling": {
            "selection": {"metric": "mae", "tie_tolerance": 0.01, "complexity_order": list(MODEL_NAMES)},
            "n_jobs": 1,
            "costs": {"under": 3, "over": 1},
            "cv": {"n_splits": 2, "val_days": 14},
            "tuning": {"sample_frac": 1.0, "n_trials": {"poisson_glm": 2, "lightgbm": 2, "mlp": 1}, "search_space": SEARCH_SPACE},
        },
        "uncertainty": {"n_boot": 200, "block_days": 7},
        "final": {"model": "lightgbm", "decision_model": "lightgbm_quantile", "refit_on": ["train", "valid"], "hyperparameters_from": "tuning"},
    }  # fmt: skip


def tuned(cfg: dict) -> dict:
    train_df = tune.load_split(cfg, "train")
    for name in MODEL_NAMES:
        tune.tune_family(name, train_df, cfg)
    select_model.run_selection(cfg)
    return cfg


@pytest.fixture
def ready(tmp_path):
    return tuned(make_project(tmp_path))


def test_training_uses_only_train_and_valid_and_records_it(tmp_path):
    cfg = tuned(make_project(tmp_path, absurd_test=True))  # wartości testowe rzędu miliona: gdyby wyciekły, model by oszalał
    meta = train.run_training(cfg)

    features = pd.read_parquet(f"{cfg['paths']['processed_dir']}/features.parquet")
    n_fit = int(features["split"].isin(["train", "valid"]).sum())
    test_start = features.loc[features["split"] == "test", "hour"].min()
    assert meta["trained_on"] == ["train", "valid"] and meta["training_rows"] == n_fit
    assert pd.Timestamp(meta["training_hour_max"]) < test_start
    assert len(meta["feature_names"]) >= 8 and meta["quantile"] == pytest.approx(0.75)

    model = joblib.load(f"{cfg['paths']['models_dir']}/model.joblib")
    valid = features[features["split"] == "valid"]
    pred = model.predict(valid[meta["feature_names"]])
    assert np.abs(valid["departures"].to_numpy() - pred).mean() < 10
    assert read_json(Path(cfg["paths"]["models_dir"], "metadata.json"))["packages"]["lightgbm"] != "brak"


def test_training_refuses_to_include_the_test_set(ready):
    bad = copy.deepcopy(ready)
    bad["final"]["refit_on"] = ["train", "valid", "test"]
    with pytest.raises(ValueError, match="train \\+ valid"):
        train.run_training(bad)


def test_evaluation_runs_once_then_the_lock_blocks_it(ready):
    cfg = ready
    train.run_training(cfg)
    report = evaluate.run_evaluation(cfg)
    lock = read_json(evaluate.lock_path(cfg))
    assert lock["forced"] is False and lock["test_rows"] == report["test_rows"]

    with pytest.raises(evaluate.TestSetAlreadyUsed, match="użyty"):
        evaluate.run_evaluation(cfg)  # drugi raz bez zgody: odmowa

    again = evaluate.run_evaluation(cfg, force=True)  # świadome powtórzenie: zapisane w blokadzie i raporcie
    assert again["forced_repeat"] is True
    lock2 = read_json(evaluate.lock_path(cfg))
    assert lock2["forced"] is True and lock2["previous_lock"]["used_utc"] == lock["used_utc"]


def test_evaluation_refuses_a_model_that_may_have_seen_the_test_set(ready):
    cfg = ready
    meta = train.run_training(cfg)
    path = Path(cfg["paths"]["models_dir"], "metadata.json")

    write_json(path, {**meta, "trained_on": ["train", "valid", "test"]})
    with pytest.raises(RuntimeError, match="wolno wyłącznie"):
        evaluate.run_evaluation(cfg)

    write_json(path, {**meta, "training_hour_max": "2099-01-01T00:00:00"})
    with pytest.raises(RuntimeError, match="sięgają zbioru testowego"):
        evaluate.run_evaluation(cfg)
    assert not evaluate.lock_path(cfg).exists()  # nieudana ocena nie zużywa testu


def test_evaluation_report_has_intervals_segments_stations_and_calibration(ready):
    cfg = ready
    train.run_training(cfg)
    report = evaluate.run_evaluation(cfg)

    features = pd.read_parquet(f"{cfg['paths']['processed_dir']}/features.parquet")
    n_test = int((features["split"] == "test").sum())
    assert report["test_rows"] == n_test and report["n_blocks"] >= 4

    head = report["headline"]
    lo, hi = head["model"]["mae_ci95"]
    assert lo <= head["model"]["mae"] <= hi
    assert head["improvement_vs_baseline_pct"]["ci95"][0] <= head["improvement_vs_baseline_pct"]["point"] <= head["improvement_vs_baseline_pct"]["ci95"][1]

    assert set(report["segments"]) == {"typ dnia", "pora doby", "miesiąc", "opady"}
    assert 0 <= report["stations"]["share_beating_baseline"] <= 1 and report["stations"]["n_stations"] == 2
    assert 0.5 < report["decision"]["coverage_quantile_model"] < 0.95
    assert len(report["calibration_mean_forecast"]) <= 10

    preds = pd.read_parquet(f"{cfg['paths']['processed_dir']}/test_predictions.parquet")
    assert len(preds) == n_test and not preds.isna().any().any() and (preds["pred_model"] >= 0).all()
    assert Path(cfg["paths"]["reports_dir"], "test_segments.csv").exists() and Path(cfg["paths"]["reports_dir"], "test_stations.csv").exists()