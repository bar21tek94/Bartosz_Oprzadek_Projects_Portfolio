"""Testy modelowania: walidacja w czasie, przeszukiwanie, reguła wyboru, Pipeline bez wycieku, tuning i wybór."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from src import select_model as sm
from src import tune
from src.cv import subsample, time_folds
from src.models import MODEL_NAMES, feature_columns, fit_quietly, make_model, make_preprocessor, sample_params, split_feature_names
from tests.test_features import build, make_inputs

SEARCH_SPACE = {
    "poisson_glm": {"alpha": [0.0, 0.01]},
    "lightgbm": {
        "n_estimators": [20, 40], "learning_rate": [0.1], "num_leaves": [7], "min_child_samples": [5],
        "subsample": [0.9], "colsample_bytree": [0.8], "reg_lambda": [0.0],
    },
    "mlp": {
        "hidden_layer_sizes": [[8]], "alpha": [0.0001], "learning_rate_init": [0.01], "max_iter": [3], "batch_size": [64],
    },
}  # fmt: skip


def synthetic_features(days: int = 100) -> pd.DataFrame:
    """Cechy dla dwóch stacji z wyraźnym rytmem dobowym (żeby modele miały czego się uczyć)."""
    panel, stations, weather, holidays_df, cfg = make_inputs(days=days)
    rng = np.random.default_rng(1)
    h = panel["hour"]
    mean = 6 + 5 * np.sin(2 * np.pi * (h.dt.hour - 8) / 24) + 3 * (h.dt.day_of_week >= 5)
    panel["departures"] = rng.poisson(np.clip(mean, 0.5, None)).astype("int32")
    table, _ = build(panel, stations, weather, holidays_df, cfg)
    return table


@pytest.fixture
def tiny(tmp_path):
    table = synthetic_features()
    table["split"] = "train"
    hours = table["hour"]
    table.loc[hours >= hours.min() + pd.Timedelta(days=60), "split"] = "valid"
    table.loc[hours >= hours.min() + pd.Timedelta(days=90), "split"] = "test"
    table.loc[table["split"] == "test", "departures"] = 1_000_000  # test ma być nietknięty: absurdalne wartości
    processed = tmp_path / "processed"
    processed.mkdir()
    table.to_parquet(processed / "features.parquet", index=False)
    cfg = {
        "project": {"random_state": 42},
        "paths": {k: str(tmp_path / k) for k in ("reports_dir", "models_dir")} | {"processed_dir": str(processed)},
        "data": {"split": {"train_end": "x", "valid_end": "y"}},
        "features": {"same_hour_weeks": 4},
        "modeling": {
            "selection": {"metric": "mae", "tie_tolerance": 0.01, "complexity_order": list(MODEL_NAMES)},
            "n_jobs": 1,
            "cv": {"n_splits": 2, "val_days": 14},
            "tuning": {"sample_frac": 1.0, "n_trials": {"poisson_glm": 2, "lightgbm": 2, "mlp": 1}, "search_space": SEARCH_SPACE},
        },
    }  # fmt: skip
    return cfg, table


# --------------------------------------------------------------------------- walidacja w czasie
def test_time_folds_are_chronological_and_expanding():
    hours = pd.Series(pd.date_range("2024-01-01", periods=24 * 60, freq="h"))
    folds = time_folds(hours, n_splits=3, val_days=10)
    assert len(folds) == 3
    train_sizes = []
    for tr, va in folds:
        assert hours.iloc[tr].max() < hours.iloc[va].min()  # walidacja zawsze PO treningu
        assert len(va) == 24 * 10  # bloki równej długości
        train_sizes.append(len(tr))
    assert train_sizes == sorted(train_sizes) and len(set(train_sizes)) == 3  # okna rozszerzające się
    assert hours.iloc[folds[-1][1]].max() == hours.max()  # ostatni blok kończy się na końcu danych
    assert hours.iloc[folds[1][1]].min() == hours.iloc[folds[0][1]].max() + pd.Timedelta(hours=1)  # bloki przylegają


def test_time_folds_reject_too_little_data():
    hours = pd.Series(pd.date_range("2024-01-01", periods=24 * 20, freq="h"))
    with pytest.raises(ValueError, match="za mało danych"):
        time_folds(hours, n_splits=3, val_days=10)


def test_subsample_is_reproducible_and_respects_fraction():
    idx = np.arange(10_000)
    a, b = subsample(idx, 0.2, seed=3), subsample(idx, 0.2, seed=3)
    assert np.array_equal(a, b) and 1500 < len(a) < 2500
    assert not np.array_equal(a, subsample(idx, 0.2, seed=4))
    assert np.array_equal(subsample(idx, 1.0, seed=3), idx)


# --------------------------------------------------------------------------- przeszukiwanie i reguła wyboru
def test_sample_params_are_unique_deterministic_and_inside_the_space():
    space = {"a": [1, 2, 3, 4], "b": ["x", "y", "z"], "c": [0.1, 0.2]}
    first, second = sample_params(space, 7, seed=0), sample_params(space, 7, seed=0)
    assert first == second and len(first) == 7
    assert len({tuple(sorted(p.items())) for p in first}) == 7
    assert all(p["a"] in space["a"] and p["b"] in space["b"] and p["c"] in space["c"] for p in first)
    assert len(sample_params({"a": [1, 2]}, 10, seed=0)) == 2  # mała siatka: bierzemy wszystko


def test_choose_model_prefers_simpler_within_tolerance():
    order = ["poisson_glm", "lightgbm", "mlp"]
    # mlp wyraźnie najlepszy (>1%): wygrywa mlp
    assert sm.choose_model({"poisson_glm": 4.50, "lightgbm": 4.46, "mlp": 4.40}, 0.01, order) == "mlp"
    # lightgbm w granicach 1% od najlepszego: wygrywa prostszy lightgbm
    assert sm.choose_model({"poisson_glm": 4.50, "lightgbm": 4.43, "mlp": 4.40}, 0.01, order) == "lightgbm"
    # wszystkie w tolerancji: wygrywa najprostszy
    assert sm.choose_model({"poisson_glm": 4.42, "lightgbm": 4.41, "mlp": 4.40}, 0.01, order) == "poisson_glm"


# --------------------------------------------------------------------------- Pipeline bez wycieku
def test_preprocessor_uses_only_training_statistics_and_removes_nans():
    table = synthetic_features()
    names = feature_columns(table)
    train, other = table.iloc[:2000], table.iloc[2000:2500].copy()
    other["lag_1"] = np.nan  # całkowity brak w nowych danych
    pre = make_preprocessor(names).fit(train[names])

    out = pre.transform(other[names])
    assert np.isfinite(out).all()  # żadnych NaN po obróbce
    assert out.shape[1] == pre.transform(train[names]).shape[1]

    count_cols = split_feature_names(names)["count"]
    stats = pre.named_steps["columns"].named_transformers_["count"].named_steps["impute"].statistics_
    expected = np.nanmedian(np.log1p(train[count_cols].to_numpy(dtype="float32")), axis=0)
    np.testing.assert_allclose(stats, expected, rtol=1e-4)  # mediana pochodzi z TRENINGU, nie z nowych danych


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_every_model_fits_predicts_non_negative_and_survives_pickling(name, tmp_path):
    table = synthetic_features()
    names = feature_columns(table)
    train, test = table.iloc[:3000], table.iloc[3000:3300]
    params = sample_params(SEARCH_SPACE[name], 1, seed=0)[0]
    model = make_model(name, params, names, random_state=42, n_jobs=1)
    fit_quietly(model, train[names], train["departures"].to_numpy())
    pred = model.predict(test[names])
    assert pred.shape == (300,) and np.isfinite(pred).all() and (pred >= 0).all()

    joblib.dump(model, tmp_path / "m.joblib")
    np.testing.assert_allclose(joblib.load(tmp_path / "m.joblib").predict(test[names]), pred)


# --------------------------------------------------------------------------- tuning
def test_tune_logs_every_trial_resumes_and_invalidates_on_new_settings(tiny):
    cfg, table = tiny
    train = table[table["split"] == "train"].reset_index(drop=True)

    assert tune.tune_family("poisson_glm", train, cfg) == 2
    log = tune.read_log(cfg)
    assert len(log) == 2 and set(log["model"]) == {"poisson_glm"}
    assert (log["mae_std"] >= 0).all() and log["mae_folds"].map(lambda s: len(json.loads(s))).eq(2).all()

    assert tune.tune_family("poisson_glm", train, cfg) == 0  # wznowienie: nic nie liczy drugi raz
    assert len(tune.read_log(cfg)) == 2

    changed = copy.deepcopy(cfg)
    changed["modeling"]["cv"]["val_days"] = 10  # inne ustawienia walidacji = stare próby nie obowiązują
    assert tune.tune_family("poisson_glm", train, changed) == 2
    assert len(tune.read_log(cfg)) == 4

    best = tune.best_trials(cfg, feature_columns(train))
    assert set(best) == {"poisson_glm"} and best["poisson_glm"]["n_trials"] == 2  # tylko próby z bieżącego odcisku


def test_tuning_refuses_anything_but_the_training_set(tiny):
    cfg, table = tiny
    with pytest.raises(AssertionError, match="wyłącznie na zbiorze treningowym"):
        tune.tune_family("poisson_glm", table[table["split"].isin(["train", "valid"])].reset_index(drop=True), cfg)


# --------------------------------------------------------------------------- wybór modelu
def test_selection_end_to_end_never_touches_the_test_set(tiny):
    cfg, table = tiny
    train = tune.load_split(cfg, "train")
    for name in MODEL_NAMES:
        tune.tune_family(name, train, cfg)

    report = sm.run_selection(cfg)
    assert report["selected"] in MODEL_NAMES and isinstance(report["beats_baseline"], bool)
    assert set(report["candidates"]) == set(MODEL_NAMES)
    for c in report["candidates"].values():
        assert c["valid"]["mae"] < 10  # test ma wartości rzędu miliona: gdyby wyciekł, MAE byłoby ogromne
        assert c["model_size_mb"] > 0 and c["fit_seconds"] >= 0

    preds = pd.read_parquet(f"{cfg['paths']['processed_dir']}/valid_predictions.parquet")
    test_start = table.loc[table["split"] == "test", "hour"].min()
    assert preds["hour"].max() < test_start and not preds.isna().any().any()
    assert {f"pred_{n}" for n in MODEL_NAMES} | {"pred_baseline"} <= set(preds.columns)
    for name in MODEL_NAMES:
        assert Path(cfg["paths"]["models_dir"], "candidates", f"{name}.joblib").exists()