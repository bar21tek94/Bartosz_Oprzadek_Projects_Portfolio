"""Testy metryk i baselines na małych przykładach z znaną odpowiedzią."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import baselines as bl
from src import metrics as mt
from tests.test_features import FCFG, build, make_inputs


def test_metrics_known_values():
    y = np.array([0, 2, 4])
    assert mt.mae(y, [1, 2, 2]) == pytest.approx(1.0)
    assert mt.rmse(y, [1, 2, 2]) == pytest.approx(np.sqrt(5 / 3))
    assert mt.bias(y, [1, 2, 2]) == pytest.approx(-1 / 3)
    assert mt.poisson_deviance(y, [0.1, 2.0, 4.0]) == pytest.approx(0.0 + 0 + 0, abs=0.2)  # prawie idealna
    assert mt.poisson_deviance([3], [3]) == pytest.approx(0.0)
    # strata kwantylowa dla q=0,9: zaniżenie o 1 kosztuje 0,9, zawyżenie o 1 kosztuje 0,1
    assert mt.pinball_loss([5], [4], 0.9) == pytest.approx(0.9)
    assert mt.pinball_loss([4], [5], 0.9) == pytest.approx(0.1)


def test_profile_mean_uses_train_groups_and_falls_back():
    train = pd.DataFrame(
        {
            "station_id": ["A", "A", "A", "B"],
            "hour_of_day": [8, 8, 9, 8],
            "is_day_off": [0, 0, 0, 0],
            "departures": [10, 20, 4, 6],
        }
    )
    new = pd.DataFrame(
        {
            "station_id": ["A", "A", "C"],
            "hour_of_day": [8, 9, 8],
            "is_day_off": [0, 1, 0],  # (A, 9, dzień wolny) nie było w treningu: spada do średniej stacja x godzina
            "departures": [0, 0, 0],
        }
    )
    pred = bl.ProfileMean().fit(train).predict(new)
    assert pred[0] == pytest.approx(15.0)
    assert pred[1] == pytest.approx(4.0)
    assert pred[2] == pytest.approx(10.0)  # nieznana stacja: średnia globalna z treningu (10,0)


def test_evaluate_baselines_on_valid_only_and_prefers_good_baseline():
    panel, stations, weather, holidays_df, cfg = make_inputs(days=60)
    # popyt = powtarzalny wzorzec tygodniowy: lag_168 powinien być prawie idealny
    h = panel["hour"]
    panel["departures"] = (3 + 2 * np.sin(2 * np.pi * (h.dt.hour) / 24) + 4 * (h.dt.day_of_week >= 5)).round().astype("int32")
    table, _ = build(panel, stations, weather, holidays_df, cfg)
    cfg = {"features": dict(FCFG)}
    report = bl.evaluate_baselines(table, cfg)

    assert report["zbior_oceny"] == "valid"
    n_valid = int((table["split"] == "valid").sum())
    assert all(r["n"] == n_valid for r in report["wyniki"].values())  # te same wiersze dla wszystkich
    best = report["wyniki"][report["najlepszy_baseline"]]["mae"]
    assert best < 0.5
    assert report["wyniki"]["ostatnia_godzina (lag_1)"]["mae"] > best  # wzorzec dobowy bije persistence