"""Metryki prognozy popytu (liczby odjazdów): błąd, odchylenie, dewiancja Poissona, strata kwantylowa."""

from __future__ import annotations

import numpy as np

POISSON_FLOOR = 0.1  # prognoza 0 jest zastępowana tą wartością w dewiancji (inaczej dewiancja = nieskończoność)


def mae(y_true, y_pred) -> float:
    return float(np.mean(np.abs(np.asarray(y_true, float) - np.asarray(y_pred, float))))


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_true, float) - np.asarray(y_pred, float)) ** 2)))


def bias(y_true, y_pred) -> float:
    """Średni błąd ze znakiem: dodatni = model zawyża popyt, ujemny = zaniża."""
    return float(np.mean(np.asarray(y_pred, float) - np.asarray(y_true, float)))


def poisson_deviance(y_true, y_pred) -> float:
    """Średnia dewiancja Poissona: naturalna miara błędu dla liczników (0 = idealna prognoza)."""
    y = np.asarray(y_true, float)
    mu = np.maximum(np.asarray(y_pred, float), POISSON_FLOOR)
    with np.errstate(divide="ignore", invalid="ignore"):
        term = np.where(y > 0, y * np.log(y / mu), 0.0)
    return float(np.mean(2.0 * (term - (y - mu))))


def pinball_loss(y_true, y_pred, quantile: float) -> float:
    """Strata kwantylowa: kara za zaniżenie jest (q) razy większa niż za zawyżenie (1 - q) dla q > 0,5."""
    diff = np.asarray(y_true, float) - np.asarray(y_pred, float)
    return float(np.mean(np.maximum(quantile * diff, (quantile - 1.0) * diff)))


def regression_report(y_true, y_pred) -> dict:
    return {
        "mae": round(mae(y_true, y_pred), 4),
        "rmse": round(rmse(y_true, y_pred), 4),
        "bias": round(bias(y_true, y_pred), 4),
        "poisson_deviance": round(poisson_deviance(y_true, y_pred), 4),
        "n": int(len(np.asarray(y_true))),
    }



def asymmetric_cost(y_true, y_pred, under: float, over: float) -> float:
    """Średni koszt błędu: każde zaniżenie prognozy o 1 odjazd kosztuje `under`, każde zawyżenie `over`."""
    diff = np.asarray(y_true, float) - np.asarray(y_pred, float)
    return float(np.mean(under * np.maximum(diff, 0.0) + over * np.maximum(-diff, 0.0)))


def quantile_from_costs(under: float, over: float) -> float:
    """Kwantyl minimalizujący koszt asymetryczny: q = under / (under + over)."""
    return float(under / (under + over))