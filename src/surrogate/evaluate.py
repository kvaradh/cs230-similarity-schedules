"""Held-out metrics and the ensemble uncertainty calibration check.

The calibration check is a verification item, not a nicety
(docs/01-design-decisions.md change 2): the reward penalises predicted activity
where the ensemble disagrees, which only does useful work if ensemble
disagreement actually predicts error. If it does not, the penalty is injecting
noise and that has to be known before a reward is built on it.

What this module measured is why the penalty has the shape it has. The linear
`mean - lambda * std` form change 2 originally specified is NOT supported:
disagreement predicts error only weakly on the scaffold-disjoint test split,
and near the leads -- the regime the reward actually operates in -- not
significantly at all. What holds in both regimes is a threshold effect, so
lambda is 0 and a flat penalty applies above a measured uncertainty threshold
instead. configs/reward.yaml carries the current figures and the history of
that threshold; this module is what recomputes them, so it does not restate
them.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred))))


def spearman(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    if len(np.unique(y_pred)) < 2:
        return float("nan")
    return float(spearmanr(y_true, y_pred).statistic)


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "rmse": round(rmse(y_true, y_pred), 4),
        "mae": round(mae(y_true, y_pred), 4),
        "spearman": round(spearman(y_true, y_pred), 4),
        "n": int(len(y_true)),
    }


def calibration_table(
    y_true: np.ndarray, y_mean: np.ndarray, y_std: np.ndarray, n_bins: int = 5
) -> pd.DataFrame:
    """Bin test predictions by ensemble std and report actual error per bin.

    Equal-count bins rather than equal-width: std is right-skewed, so
    equal-width bins would leave the high-uncertainty bins nearly empty and the
    comparison that matters would rest on a handful of molecules.
    """
    y_true, y_mean, y_std = map(np.asarray, (y_true, y_mean, y_std))
    err = np.abs(y_true - y_mean)

    # duplicates="drop" because ties in std can make quantile edges collapse;
    # the number of bins returned is then smaller than requested, which is
    # reported rather than silently patched.
    bins = pd.qcut(y_std, q=n_bins, duplicates="drop")
    df = pd.DataFrame({"std": y_std, "abs_err": err, "bin": bins})
    out = (
        df.groupby("bin", observed=True)
        .agg(
            n=("abs_err", "size"),
            std_min=("std", "min"),
            std_max=("std", "max"),
            mean_ensemble_std=("std", "mean"),
            mean_abs_error=("abs_err", "mean"),
            rmse=("abs_err", lambda e: float(np.sqrt(np.mean(e**2)))),
        )
        .reset_index(drop=True)
    )
    out.insert(0, "bin", range(1, len(out) + 1))
    return out.round(4)


def calibration_summary(y_true, y_mean, y_std) -> dict[str, float]:
    """Does disagreement predict error? One number, plus the direction."""
    err = np.abs(np.asarray(y_true) - np.asarray(y_mean))
    std = np.asarray(y_std)
    if len(np.unique(std)) < 2:
        return {"spearman_std_vs_abs_error": float("nan"), "verdict": "degenerate std"}
    rho = float(spearmanr(std, err).statistic)
    verdict = (
        "disagreement predicts error" if rho >= 0.2
        else "weak or no relationship -- uncertainty penalty may inject noise"
    )
    return {"spearman_std_vs_abs_error": round(rho, 4), "verdict": verdict}
