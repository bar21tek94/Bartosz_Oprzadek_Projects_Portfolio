"""Walidacja krzyżowa w czasie: okna rozszerzające się wewnątrz zbioru treningowego.

Zwykła walidacja krzyżowa losowo miesza wiersze, więc "przyszłość" trafiałaby do treningu. Tutaj walidacja to
zawsze blok kolejnych dni leżący PO całym treningu danego foldu. Fold k trenuje na wszystkim, co wcześniejsze.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def time_folds(hours: pd.Series, n_splits: int, val_days: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Zwraca listę (indeksy_treningu, indeksy_walidacji). Ostatni blok walidacyjny kończy się na końcu danych."""
    h = pd.Series(hours).reset_index(drop=True).to_numpy("datetime64[ns]")
    end = pd.Timestamp(h.max()).floor("D") + pd.Timedelta(days=1)
    folds = []
    for k in range(n_splits):
        val_stop = end - pd.Timedelta(days=val_days * (n_splits - 1 - k))
        val_start = val_stop - pd.Timedelta(days=val_days)
        train_idx = np.flatnonzero(h < val_start.to_datetime64())
        val_idx = np.flatnonzero((h >= val_start.to_datetime64()) & (h < val_stop.to_datetime64()))
        if len(train_idx) == 0 or len(val_idx) == 0:
            raise ValueError(
                f"Fold {k}: za mało danych na {n_splits} bloków po {val_days} dni. "
                "Zmniejsz n_splits lub val_days w config.yaml."
            )
        folds.append((train_idx, val_idx))
    return folds


def subsample(idx: np.ndarray, frac: float, seed: int) -> np.ndarray:
    """Powtarzalny losowy podzbiór indeksów (tylko do przyspieszenia tuningu)."""
    if frac >= 1.0:
        return idx
    rng = np.random.default_rng(seed)
    return idx[rng.random(len(idx)) < frac]