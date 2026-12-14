"""Niepewność wyniku: bootstrap blokowy po tygodniach.

Sąsiednie godziny są ze sobą skorelowane (pogoda, święta, poziom popytu), więc losowanie pojedynczych wierszy dałoby
zbyt wąskie przedziały. Losujemy ze zwracaniem CAŁE BLOKI (domyślnie tygodnie) i za każdym razem liczymy średni błąd.
Przedział 95% to 2,5 i 97,5 percentyl z tych powtórzeń. Różnice między modelami liczymy na tych samych losowaniach
(porównanie sparowane), więc wiemy, czy przewaga jest stabilna.

Uruchomienie: `python -m src.uncertainty` (po `python -m src.select_model`, opcjonalnie po stacking i decision).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import load_config, parse_args, path_of
from src.features import TARGET
from src.metrics import quantile_from_costs
from src.utils import get_logger, utc_now_iso, write_json

log = get_logger("uncertainty")


def block_bootstrap(losses: np.ndarray, blocks: np.ndarray, n_boot: int, seed: int) -> np.ndarray:
    """Macierz (n_boot, liczba_modeli): średnia strata po losowaniu bloków ze zwracaniem."""
    ids, inverse = np.unique(blocks, return_inverse=True)
    sums = np.zeros((len(ids), losses.shape[1]))
    np.add.at(sums, inverse, losses)
    counts = np.bincount(inverse).astype(float)
    draw = np.random.default_rng(seed).integers(0, len(ids), size=(n_boot, len(ids)))
    return sums[draw].sum(axis=1) / counts[draw].sum(axis=1)[:, None]


def interval(values: np.ndarray, point: float, digits: int = 3) -> dict:
    lo, hi = np.percentile(values, [2.5, 97.5])
    return {"point": round(float(point), digits), "ci95": [round(float(lo), digits), round(float(hi), digits)]}


def summarize(losses: pd.DataFrame, blocks: np.ndarray, n_boot: int, seed: int) -> tuple[dict, np.ndarray]:
    boot = block_bootstrap(losses.to_numpy(), blocks, n_boot, seed)
    return {c: interval(boot[:, i], losses[c].mean()) for i, c in enumerate(losses.columns)}, boot


def improvement(boot: np.ndarray, columns: list[str], model: str, reference: str, point: float) -> dict:
    """Poprawa (%) modelu względem odniesienia na tych samych losowaniach; `share_better` = udział losowań z poprawą."""
    i, j = columns.index(model), columns.index(reference)
    pct = 100 * (boot[:, j] - boot[:, i]) / boot[:, j]
    return {**interval(pct, point, 2), "share_better": round(float(np.mean(pct > 0)), 3)}


def run_uncertainty(cfg: dict) -> dict:
    preds = pd.read_parquet(path_of(cfg, "processed_dir") / "valid_predictions.parquet")
    n_boot, days = int(cfg["uncertainty"]["n_boot"]), int(cfg["uncertainty"]["block_days"])
    seed = int(cfg["project"]["random_state"])
    blocks = ((preds["hour"] - preds["hour"].min()).dt.days // days).to_numpy()
    y = preds[TARGET].to_numpy()

    models = [c.removeprefix("pred_") for c in preds.columns if c.startswith("pred_") and c != "pred_quantile"]
    abs_err = pd.DataFrame({m: np.abs(y - preds[f"pred_{m}"].to_numpy()) for m in models})
    mae, boot = summarize(abs_err, blocks, n_boot, seed)
    cols = list(abs_err.columns)

    def pct(a: str, b: str) -> float:
        return 100 * (abs_err[b].mean() - abs_err[a].mean()) / abs_err[b].mean()

    report = {
        "created_utc": utc_now_iso(), "n_boot": n_boot, "block_days": days, "n_blocks": int(len(np.unique(blocks))),
        "mae": mae,
        "mae_improvement_vs_baseline_pct": {m: improvement(boot, cols, m, "baseline", pct(m, "baseline")) for m in cols if m != "baseline"},
    }  # fmt: skip
    if "stacking" in cols:
        report["stacking_vs_lightgbm_pct"] = improvement(boot, cols, "stacking", "lightgbm", pct("stacking", "lightgbm"))
    if "lightgbm" in cols and "poisson_glm" in cols:
        report["lightgbm_vs_poisson_glm_pct"] = improvement(boot, cols, "lightgbm", "poisson_glm", pct("lightgbm", "poisson_glm"))

    if "pred_quantile" in preds:
        under, over = float(cfg["modeling"]["costs"]["under"]), float(cfg["modeling"]["costs"]["over"])
        cost = pd.DataFrame(
            {
                m: under * np.maximum(y - preds[f"pred_{m}"].to_numpy(), 0) + over * np.maximum(preds[f"pred_{m}"].to_numpy() - y, 0)
                for m in ("baseline", "lightgbm", "quantile")
            }
        ) * 1000  # fmt: skip
        cost_ci, cboot = summarize(cost, blocks, n_boot, seed)
        ccols = list(cost.columns)
        report["cost_per_1000_station_hours"] = cost_ci
        report["cost_saving_quantile_vs_mean_pct"] = improvement(
            cboot, ccols, "quantile", "lightgbm", 100 * (cost["lightgbm"].mean() - cost["quantile"].mean()) / cost["lightgbm"].mean()
        )
        report["cost_quantile"] = round(quantile_from_costs(under, over), 4)
    write_json(path_of(cfg, "reports_dir") / "uncertainty_valid.json", report)
    return report


def main() -> None:
    args = parse_args("Przedziały ufności bootstrapem blokowym (zbiór walidacyjny).")
    report = run_uncertainty(load_config(args.config))
    log.info("Bloków: %d. MAE z przedziałami 95%%: %s", report["n_blocks"], {m: (v["point"], v["ci95"]) for m, v in report["mae"].items()})


if __name__ == "__main__":
    main()