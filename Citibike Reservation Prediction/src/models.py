"""Modele prognozy popytu: regresja Poissona, LightGBM i sieć neuronowa (MLP), wszystkie jako Pipeline.

Cała obróbka cech (uzupełnianie braków, skalowanie, kodowanie) jest wewnątrz Pipeline, więc dopasowuje się
wyłącznie do danych treningowych danego dopasowania (także w każdym foldzie walidacji w czasie).
"""

from __future__ import annotations

import hashlib
import itertools
import json
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import PoissonRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.features import ID_COLUMNS, TARGET

MODEL_NAMES = ("poisson_glm", "lightgbm", "mlp")


# --------------------------------------------------------------------------- cechy
def feature_columns(df: pd.DataFrame) -> list[str]:
    """Nazwy cech = wszystkie kolumny poza identyfikatorami i celem."""
    return [c for c in df.columns if c not in ID_COLUMNS + [TARGET]]


def add_interactions(df: pd.DataFrame) -> pd.DataFrame:
    """Interakcja godzina x dzień wolny (48 wartości): rytm dobowy jest inny w dni robocze i wolne (wniosek z EDA)."""
    out = df.copy()
    out["hour_dayoff"] = out["hour_of_day"] + 24 * out["is_day_off"]
    return out


def to_float32(df: pd.DataFrame) -> pd.DataFrame:
    return df.astype("float32")


def split_feature_names(names: list[str]) -> dict[str, list[str]]:
    """Dzieli cechy na grupy o różnej obróbce (liczniki są skośne, więc dostają logarytm)."""
    have = set(names)
    return {
        "count": [n for n in names if n.startswith(("lag_", "roll_mean_", "same_hour_mean_"))],
        "ratio": [n for n in names if n.startswith("level_ratio_")],
        "numeric": [n for n in names if n.startswith(("temp_", "precip_", "wind_"))]
        + [n for n in ("lat", "lng", "dist_center_km", "days_since_first_obs") if n in have]
        + [n for n in ("hour_sin", "hour_cos", "doy_sin", "doy_cos", "is_weekend", "is_holiday", "is_day_off") if n in have],
        "categorical": ["hour_dayoff", "day_of_week", "month"],
    }


def _log_pipeline(fn) -> Pipeline:
    return Pipeline(
        [
            ("log", FunctionTransformer(fn)),
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
        ]
    )


def make_preprocessor(names: list[str]) -> Pipeline:
    """Obróbka dla modeli liniowych i sieci: interakcja, float32, logarytmy, uzupełnianie braków, skalowanie, one-hot."""
    g = split_feature_names(names)
    columns = ColumnTransformer(
        [
            ("count", _log_pipeline(np.log1p), g["count"]),
            ("ratio", _log_pipeline(np.log), g["ratio"]),
            (
                "numeric",
                Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]),
                g["numeric"],
            ),
            ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float32), g["categorical"]),
        ],
        sparse_threshold=0.0,
    )
    return Pipeline(
        [
            ("interactions", FunctionTransformer(add_interactions)),
            ("float32", FunctionTransformer(to_float32)),
            ("columns", columns),
        ]
    )


# --------------------------------------------------------------------------- modele
def _sqrt(y):
    return np.sqrt(np.asarray(y, dtype=float))


def _square_plus_quarter(z):
    """Odwrócenie pierwiastka: dla zmiennej Poissona E[Y] ~ (E[sqrt Y])^2 + Var(sqrt Y), a ta wariancja ~ 0,25."""
    return np.maximum(np.asarray(z, dtype=float), 0.0) ** 2 + 0.25


def make_model(name: str, params: dict, names: list[str], random_state: int, n_jobs: int = -1):
    """Buduje niedopasowany model (Pipeline) o danej nazwie i hiperparametrach."""
    if name == "poisson_glm":
        return Pipeline([("pre", make_preprocessor(names)), ("model", PoissonRegressor(max_iter=300, **params))])
    if name == "lightgbm":
        model = lgb.LGBMRegressor(
            objective="poisson", subsample_freq=1, random_state=random_state, n_jobs=n_jobs, verbose=-1, **params
        )
        return Pipeline([("float32", FunctionTransformer(to_float32)), ("model", model)])
    if name == "mlp":
        p = dict(params)
        p["hidden_layer_sizes"] = tuple(p["hidden_layer_sizes"])
        mlp = MLPRegressor(solver="adam", early_stopping=False, random_state=random_state, **p)
        inner = Pipeline([("pre", make_preprocessor(names)), ("model", mlp)])
        # Sieć uczy się na pierwiastku z popytu (stabilizuje wariancję liczników), potem wynik jest odwracany.
        return TransformedTargetRegressor(
            regressor=inner, func=_sqrt, inverse_func=_square_plus_quarter, check_inverse=False
        )
    raise ValueError(f"Nieznany model: {name}. Dostępne: {MODEL_NAMES}")


def fit_quietly(model, X: pd.DataFrame, y: np.ndarray):
    """Dopasowanie bez ostrzeżeń o zbieżności (sieć celowo uczymy przez stałą liczbę epok)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(X, y)
    return model


# --------------------------------------------------------------------------- przeszukiwanie hiperparametrów
def sample_params(space: dict, n_trials: int, seed: int) -> list[dict]:
    """Losuje do `n_trials` różnych konfiguracji z siatki (powtarzalnie, bez powtórzeń)."""
    keys = sorted(space)
    combos = list(itertools.product(*[space[k] for k in keys]))
    if len(combos) <= n_trials:
        chosen = range(len(combos))
    else:
        chosen = np.random.default_rng(seed).choice(len(combos), size=n_trials, replace=False)
    return [dict(zip(keys, combos[i], strict=True)) for i in chosen]


def trial_id(name: str, params: dict) -> str:
    return hashlib.sha1(json.dumps([name, params], sort_keys=True).encode()).hexdigest()[:10]



def make_quantile_model(params: dict, quantile: float, random_state: int, n_jobs: int = -1):
    """LightGBM prognozujący kwantyl popytu (np. 0,75), z hiperparametrami wybranymi dla modelu średniej."""
    model = lgb.LGBMRegressor(
        objective="quantile", alpha=quantile, subsample_freq=1, random_state=random_state,
        n_jobs=n_jobs, verbose=-1, **params,
    )  # fmt: skip
    return Pipeline([("float32", FunctionTransformer(to_float32)), ("model", model)])