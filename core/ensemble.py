"""
Cross-Sectional Multi-Architecture Ensemble Scoring for highflyer_v2.
Combines GRU_ATTN / Causal TCN / Patch-Transformer / AlphaNet with zero OOS leakage:
- Weights fit strictly on Validation fold metrics (positive RankIC / ICIR weighting or Equal Weight).
- Cross-sectionally z-scores each model's predictions per trading date before blending so
  architectures with different output variances contribute fairly.
- Computes pairwise inter-model prediction correlation matrix to quantify ensemble diversity.
"""

from typing import Dict, List, Tuple
import numpy as np
import pandas as pd


def zscore_per_date(dates: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Standardize prediction vector cross-sectionally within each trading day."""
    df = pd.DataFrame({"date": dates, "v": values})
    mean = df.groupby("date")["v"].transform("mean").to_numpy()
    std = df.groupby("date")["v"].transform("std").fillna(1.0).to_numpy()
    return ((values - mean) / (std + 1e-6)).astype(np.float32)


def compute_rank_ic_weights(val_metrics_by_model: Dict[str, Dict[str, float]], floor: float = 0.0) -> Dict[str, float]:
    """
    Compute normalized ensemble weights strictly from validation fold RankIC (+ 0.5 * ICIR tilt).
    If all models have <= 0 validation score, falls back smoothly to equal weighting.
    """
    raw = {}
    for m, vm in val_metrics_by_model.items():
        ric = float(vm.get("rank_ic", 0.0))
        ic = float(vm.get("ic", 0.0))
        score = max(floor, ric + 0.3 * ic)
        raw[m] = score
    total = sum(raw.values())
    if total <= 1e-8:
        n = max(1, len(val_metrics_by_model))
        return {m: round(1.0 / n, 4) for m in val_metrics_by_model}
    return {m: round(v / total, 4) for m, v in raw.items()}


def blend_predictions_cross_sectional(
    dates: np.ndarray,
    preds_alpha_by_model: Dict[str, np.ndarray],
    preds_prob_by_model: Dict[str, np.ndarray],
    weights: Dict[str, float],
    standardize_alpha: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """Blend multiple models' alpha and probability predictions using normalized weights."""
    active = [m for m in weights if m in preds_alpha_by_model and weights[m] > 0]
    if not active:
        active = list(preds_alpha_by_model.keys())
        w_map = {m: 1.0 / len(active) for m in active}
    else:
        w_sum = sum(weights[m] for m in active)
        w_map = {m: weights[m] / w_sum for m in active}

    alpha_sum = np.zeros_like(preds_alpha_by_model[active[0]], dtype=np.float64)
    prob_sum = np.zeros_like(preds_prob_by_model[active[0]], dtype=np.float64)

    for m in active:
        a = preds_alpha_by_model[m].astype(np.float64)
        if standardize_alpha:
            a = zscore_per_date(dates, a).astype(np.float64)
        p = preds_prob_by_model[m].astype(np.float64)
        w = w_map[m]
        alpha_sum += w * a
        prob_sum += w * p

    return alpha_sum.astype(np.float32), np.clip(prob_sum, 0.0, 1.0).astype(np.float32)


def compute_prediction_correlation_matrix(preds_by_model: Dict[str, np.ndarray]) -> Dict[str, Dict[str, float]]:
    """Pairwise Pearson correlation across model alpha predictions."""
    names = sorted(preds_by_model.keys())
    matrix: Dict[str, Dict[str, float]] = {}
    for a in names:
        matrix[a] = {}
        va = preds_by_model[a].astype(np.float64)
        for b in names:
            vb = preds_by_model[b].astype(np.float64)
            if np.std(va) < 1e-8 or np.std(vb) < 1e-8:
                corr = 0.0
            else:
                corr = float(np.corrcoef(va, vb)[0, 1])
                if not np.isfinite(corr):
                    corr = 0.0
            matrix[a][b] = round(corr, 4)
    return matrix
