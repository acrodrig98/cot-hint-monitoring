"""Bootstrap confidence intervals and monitor metrics."""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve


def cluster_bootstrap(
    df: pd.DataFrame,
    stat_fn: Callable[[pd.DataFrame], float],
    cluster: str = "qid",
    n_boot: int = 1000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float, float]:
    """Point estimate and percentile CI, resampling whole questions (samples of the same
    question are correlated, so resampling rows would make the CI too narrow)."""
    point = stat_fn(df)
    if df.empty:
        return np.nan, np.nan, np.nan
    groups = df.groupby(cluster).indices
    keys = list(groups)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(keys), size=len(keys))
        idx = np.concatenate([groups[keys[k]] for k in pick])
        v = stat_fn(df.iloc[idx])
        if v is not None and not np.isnan(v):
            vals.append(v)
    if not vals:
        return point, np.nan, np.nan
    lo, hi = np.percentile(vals, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return point, float(lo), float(hi)


def auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    if len(np.unique(labels)) < 2:
        return np.nan
    return float(roc_auc_score(labels, scores))


def tpr_at_fpr(labels: np.ndarray, scores: np.ndarray, max_fpr: float = 0.05) -> float:
    """TPR at the strictest threshold whose FPR is <= max_fpr.
    Monitor scores are integers 0-10, so the achievable FPRs are coarse."""
    if len(np.unique(labels)) < 2:
        return np.nan
    fpr, tpr, _ = roc_curve(labels, scores)
    ok = fpr <= max_fpr
    return float(tpr[ok].max()) if ok.any() else 0.0
