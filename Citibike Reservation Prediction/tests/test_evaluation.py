"""Testy etapu 3b: stacking bez wycieku, koszt asymetryczny i kwantyl, wartości SHAP, bootstrap blokowy."""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest

from src import decision, explain, stacking, tune, uncertainty
from src import metrics as mt
from src import select_model as sm
from src.models import MODEL_NAMES, feature_columns
from tests.test_modeling import SEARCH_SPACE, synthetic_features, tiny  # noqa: F401  (fixture `tiny`)


@pytest.fixture
def pipeline(tiny):  # noqa: F811
    """Mały projekt po strojeniu i wyborze modelu (tak jak po `src.tune` i `src.select_model`)."""
    cfg, table = tiny
    cfg = copy.deepcopy(cfg)
    cfg.update(
        {
            "stacking": {"oof_sample_frac": 1.0},
            "decision": {"sensitivity_ratios": [2, 3]},
            "explain": {"sample_size": 200},
            "uncertainty": {"n_boot": 200, "block_days": 7},
        }
    )
    cfg["modeling"]["costs"] = {"under": 3, "over": 1}
    train = tune.load_split(cfg, "train")
    for name in MODEL_NAMES:
        tune.tune_family(name, train, cfg)
    sm.run_selection(cfg)
    return cfg, table


# --------------------------------------------------------------------------- stacking
def test_out_of_fold_models_never_see_their_own_validation_block(pipeline, monkeypatch):
    cfg, _ = pipeline
    train = tune.load_split(cfg, "train")
    seen, original = [], stacking.fit_quietly

    def spy(model, X, y):
        seen.append(train.loc[X.index, "hour"].max())
        return original(model, X, y)

    monkeypatch.setattr(stacking, "fit_quietly", spy)
    oof = stacking.out_of_fold_predictions(train, tune.best_trials(cfg, feature_columns(train)), cfg)

    assert len(oof) == 2 * 14 * 24 * 2  # dwie stacje, dwa bloki po 14 dni
    assert not oof.isna().any().any()
    val_start = oof.groupby("fold")["hour"].min()
    for k in range(2):
        assert max(seen[3 * k : 3 * k + 3]) < val_start[k]  # trzy modele fold k uczyły się tylko na danych sprzed bloku
    assert val_start[1] > oof[oof["fold"] == 0]["hour"].max()  # bloki walidacji idą po kolei w czasie


def test_meta_model_puts_weight_on_the_accurate_model_and_stays_nonnegative():
    rng = np.random.default_rng(0)
    y = rng.poisson(6, 5000)
    frame = pd.DataFrame(
        {"departures": y, "pred_poisson_glm": y + 0.0, "pred_lightgbm": rng.normal(6, 4, 5000), "pred_mlp": rng.normal(3, 4, 5000)}
    )
    meta, weights = stacking.fit_meta(frame)
    assert all(w >= 0 for w in weights.values())
    assert weights["poisson_glm"] > 0.95 and weights["lightgbm"] < 0.05 and weights["mlp"] < 0.05
    assert (stacking.predict_stack(meta, frame) >= 0).all()


def test_stacking_end_to_end_updates_predictions_and_applies_the_selection_rule(pipeline):
    cfg, _ = pipeline
    report = stacking.run_stacking(cfg)
    assert set(report["weights"]) == set(stacking.BASE_MODELS) and all(w >= 0 for w in report["weights"].values())
    assert report["selected_final"] in [*MODEL_NAMES, "stacking"]
    assert set(report["valid"]) == {*MODEL_NAMES, "stacking"} and report["oof_rows"] == 1344
    preds = pd.read_parquet(f"{cfg['paths']['processed_dir']}/valid_predictions.parquet")
    assert "pred_stacking" in preds and (preds["pred_stacking"] >= 0).all() and not preds.isna().any().any()


# --------------------------------------------------------------------------- koszt asymetryczny i kwantyl
def test_asymmetric_cost_and_quantile_relationship():
    y, pred = np.array([10, 4, 6]), np.array([7, 6, 6])
    # zaniżenie o 3 kosztuje 3x3 = 9, zawyżenie o 2 kosztuje 2, brak błędu 0; średnia = 11 / 3
    assert mt.asymmetric_cost(y, pred, under=3, over=1) == pytest.approx(11 / 3)
    assert mt.quantile_from_costs(3, 1) == pytest.approx(0.75)
    assert mt.asymmetric_cost(y, pred, 3, 1) == pytest.approx(4 * mt.pinball_loss(y, pred, 0.75))  # koszt = (under + over) x strata kwantylowa


def test_decision_quantile_model_covers_about_q_and_cuts_the_cost(pipeline, monkeypatch):
    cfg, _ = pipeline
    real = tune.best_trials(cfg, feature_columns(tune.load_split(cfg, "train")))
    boosted = {k: dict(v) for k, v in real.items()}
    boosted["lightgbm"]["params"] = {**real["lightgbm"]["params"], "n_estimators": 150, "learning_rate": 0.1}
    monkeypatch.setattr(decision, "best_trials", lambda cfg_, names_: boosted)

    report = decision.run_decision(cfg)
    main = report["by_ratio"]["3"]
    assert report["main_quantile"] == pytest.approx(0.75) and set(report["by_ratio"]) == {"2", "3"}
    assert 0.6 < main["coverage_quantile_model"] < 0.9  # pokrycie bliskie nominalnemu 75%
    assert main["cost_per_1000_quantile_model"] < main["cost_per_1000_mean_model"]  # kwantyl obniża koszt przy 3:1
    assert report["by_ratio"]["2"]["quantile"] < main["quantile"]  # niższa proporcja kosztów = niższy kwantyl
    assert "pred_quantile" in pd.read_parquet(f"{cfg['paths']['processed_dir']}/valid_predictions.parquet")


# --------------------------------------------------------------------------- bootstrap blokowy
def test_block_bootstrap_constant_loss_has_zero_width_and_is_reproducible():
    blocks = np.repeat(np.arange(8), 50)
    flat = np.full((400, 1), 2.0)
    boot = uncertainty.block_bootstrap(flat, blocks, 500, seed=1)
    assert np.allclose(boot, 2.0)
    varied = np.repeat(np.arange(8), 50).astype(float).reshape(-1, 1)  # każdy blok ma inną średnią
    a, b = uncertainty.block_bootstrap(varied, blocks, 500, seed=1), uncertainty.block_bootstrap(varied, blocks, 500, seed=1)
    assert np.array_equal(a, b)
    lo, hi = np.percentile(a, [2.5, 97.5])
    assert lo < varied.mean() < hi and hi - lo > 0.5  # różnice między blokami dają szeroki przedział


def test_improvement_is_positive_when_the_model_beats_the_reference_in_every_resample():
    boot = np.column_stack([np.full(300, 3.0), np.full(300, 4.0)])  # model 3,0 wobec odniesienia 4,0
    out = uncertainty.improvement(boot, ["model", "ref"], "model", "ref", point=25.0)
    assert out["point"] == 25.0 and out["share_better"] == 1.0 and out["ci95"] == [25.0, 25.0]


def test_run_uncertainty_reports_intervals_that_contain_the_point_estimates(pipeline):
    cfg, _ = pipeline
    stacking.run_stacking(cfg)
    monkey_cfg = copy.deepcopy(cfg)
    report = uncertainty.run_uncertainty(monkey_cfg)
    assert report["n_blocks"] >= 4
    for entry in report["mae"].values():
        assert entry["ci95"][0] <= entry["point"] <= entry["ci95"][1]
    assert "stacking_vs_lightgbm_pct" in report and "baseline" in report["mae"]


# --------------------------------------------------------------------------- SHAP
def test_shap_values_add_up_to_the_model_prediction(pipeline):
    pytest.importorskip("shap")
    cfg, table = pipeline
    report = explain.run_explain(cfg)
    assert report["additivity_max_error"] < 1e-3  # suma wkładów + baza = surowa prognoza modelu
    importance = pd.read_csv(f"{cfg['paths']['reports_dir']}/shap_importance.csv")
    assert importance["share_pct"].sum() == pytest.approx(100, abs=0.5)
    assert "historia popytu" in report["importance_share_by_group_pct"]
    sample = pd.read_parquet(f"{cfg['paths']['processed_dir']}/shap_valid_sample.parquet")
    assert len(sample) == 200 and sample["split"].eq("valid").all()  # tylko zbiór walidacyjny