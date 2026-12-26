"""Metrics for hospital-level error, CPD and certificate evaluation.

All hospital targets are patient-weighted: windows are averaged within a
patient first, then patients are averaged with equal weight. For T1 SIVEP each
patient has one record, so patient weighting reduces to the hospital mean.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score


def patient_weighted_mean(values: np.ndarray, patient_ids: np.ndarray) -> float:
    """Average ``values`` within each patient, then average across patients."""
    values_array = np.asarray(values, dtype=float)
    ids = np.asarray(patient_ids)
    if values_array.ndim != 1 or ids.ndim != 1 or values_array.shape != ids.shape:
        raise ValueError("values and patient_ids must be one-dimensional and the same length")
    if values_array.size == 0:
        raise ValueError("Cannot average empty arrays")
    _, inverse = np.unique(ids, return_inverse=True)
    counts = np.bincount(inverse)
    sums = np.bincount(inverse, weights=values_array)
    return float(np.mean(sums / counts))


def patient_weighted_brier(
    y_true: np.ndarray, y_prob: np.ndarray, patient_ids: np.ndarray
) -> float:
    """Patient-weighted Brier score."""
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(y_prob, dtype=float)
    if y.shape != p.shape:
        raise ValueError("y_true and y_prob must have the same shape")
    return patient_weighted_mean((y - p) ** 2, patient_ids)


def hospital_error(y_true: np.ndarray, y_prob: np.ndarray, patient_ids: np.ndarray) -> float:
    """Primary target ``e_h = sqrt(Brier_h)``, patient-weighted."""
    return float(np.sqrt(max(patient_weighted_brier(y_true, y_prob, patient_ids), 0.0)))


def l2_norm(values: np.ndarray, patient_ids: np.ndarray | None = None) -> float:
    """Root-mean-square norm, optionally patient-weighted."""
    array = np.asarray(values, dtype=float)
    if patient_ids is None:
        return float(np.sqrt(np.mean(array**2)))
    return float(np.sqrt(max(patient_weighted_mean(array**2, patient_ids), 0.0)))


def triangle_inequality_bounds(distance: float, clinical_error: float) -> tuple[float, float]:
    """Bounds on ``||f_F - Y||`` from ``D = ||f_F - f_C||`` and ``||f_C - Y||``."""
    if distance < 0.0 or clinical_error < 0.0:
        raise ValueError("Norms must be non-negative")
    return abs(distance - clinical_error), distance + clinical_error


def patient_weighted_auroc(
    y_true: np.ndarray, y_prob: np.ndarray, patient_ids: np.ndarray | None = None
) -> float:
    """Patient-weighted AUROC (average labels/probabilities within patient first)."""
    y = np.asarray(y_true, dtype=float).reshape(-1)
    p = np.asarray(y_prob, dtype=float).reshape(-1)
    if y.shape != p.shape:
        raise ValueError("y_true and y_prob must have the same shape")
    if y.size == 0:
        return float("nan")
    if patient_ids is not None:
        ids = np.asarray(patient_ids)
        if ids.shape != y.shape:
            raise ValueError("patient_ids must have the same shape as y_true")
        _, inverse = np.unique(ids, return_inverse=True)
        counts = np.bincount(inverse).astype(float)
        y = np.bincount(inverse, weights=y) / counts
        p = np.bincount(inverse, weights=p) / counts
    if np.unique(y).size < 2:
        return float("nan")
    return float(roc_auc_score((y > 0.5).astype(int), p))


def observed_expected_ratio(
    y_true: np.ndarray, y_prob: np.ndarray, patient_ids: np.ndarray | None = None
) -> float:
    """Observed / expected event ratio, patient-weighted (NaN when expected is zero)."""
    y = np.asarray(y_true, dtype=float).reshape(-1)
    p = np.asarray(y_prob, dtype=float).reshape(-1)
    if y.shape != p.shape:
        raise ValueError("y_true and y_prob must have the same shape")
    if y.size == 0:
        return float("nan")
    if patient_ids is not None:
        ids = np.asarray(patient_ids)
        if ids.shape != y.shape:
            raise ValueError("patient_ids must have the same shape as y_true")
        _, inverse = np.unique(ids, return_inverse=True)
        counts = np.bincount(inverse).astype(float)
        y = np.bincount(inverse, weights=y) / counts
        p = np.bincount(inverse, weights=p) / counts
    expected = float(np.mean(p))
    if not np.isfinite(expected) or expected <= 0.0:
        return float("nan")
    return float(np.mean(y) / expected)


def coverage(observed: np.ndarray, upper: np.ndarray) -> float:
    """Fraction of hospitals whose observed error is at most the certificate."""
    obs = np.asarray(observed, dtype=float)
    bounds = np.asarray(upper, dtype=float)
    if obs.shape != bounds.shape or obs.size == 0:
        raise ValueError("observed and upper must be non-empty and the same shape")
    return float(np.mean(obs <= bounds))


def mean_slack(observed: np.ndarray, upper: np.ndarray) -> float:
    """Mean slack ``U - e``; can be negative when a certificate misses."""
    obs = np.asarray(observed, dtype=float)
    bounds = np.asarray(upper, dtype=float)
    if obs.shape != bounds.shape or obs.size == 0:
        raise ValueError("observed and upper must be non-empty and the same shape")
    return float(np.mean(bounds - obs))


def spearman_correlation(x: np.ndarray, y: np.ndarray) -> float:
    """Spearman rank correlation, returning NaN when undefined."""
    from scipy.stats import spearmanr

    x_array = np.asarray(x, dtype=float)
    y_array = np.asarray(y, dtype=float)
    if x_array.size != y_array.size or x_array.size < 2:
        return float("nan")
    if np.all(x_array == x_array[0]) or np.all(y_array == y_array[0]):
        return float("nan")
    result = spearmanr(x_array, y_array)
    return float(result.statistic)


def auroc_flag_failed(scores: np.ndarray, failed: np.ndarray) -> float:
    """AUROC for flagging failed hospitals (higher score = more likely failed)."""
    score_array = np.asarray(scores, dtype=float)
    failed_array = np.asarray(failed, dtype=int)
    if score_array.shape != failed_array.shape:
        raise ValueError("scores and failed must have the same shape")
    if np.unique(failed_array).size < 2:
        return float("nan")
    return float(roc_auc_score(failed_array, score_array))


def worst_decile_mean(values: np.ndarray, fraction: float = 0.10) -> float:
    """Mean of the worst ``ceil(fraction * n)`` values (largest Brier scores)."""
    array = np.asarray(values, dtype=float)
    if array.size == 0:
        raise ValueError("Cannot summarise empty values")
    if not 0.0 < fraction <= 1.0:
        raise ValueError("fraction must be in (0, 1]")
    k = max(1, int(np.ceil(fraction * array.size)))
    return float(np.mean(np.sort(array)[-k:]))


def intercept_recalibrated_brier(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    patient_ids: np.ndarray | None = None,
    eps: float = 1e-6,
) -> tuple[float, float]:
    """Intercept-recalibrated (in-probability-logit) patient-weighted Brier and logit shift.

    Removes pure marginal prevalence / O-E calibration offset at target hospital ``h``
    so remaining error reflects discrimination, spread, and practice-driven reordering.
    For target evaluation only (never called on label-free certificates).
    """
    y = np.asarray(y_true, dtype=float).reshape(-1)
    p = np.asarray(y_prob, dtype=float).reshape(-1)
    if y.shape != p.shape:
        raise ValueError("y_true and y_prob must have the same shape")
    if y.size == 0:
        raise ValueError("Cannot recalibrate empty arrays")
    p_clip = np.clip(p, eps, 1.0 - eps)
    if patient_ids is not None:
        ids = np.asarray(patient_ids)
        if ids.shape != y.shape:
            raise ValueError("patient_ids must have the same shape as y_true")

        def weight_fn(vals: np.ndarray) -> float:
            return patient_weighted_mean(vals, ids)
    else:

        def weight_fn(vals: np.ndarray) -> float:
            return float(np.mean(vals))

    target_mean = weight_fn(y)
    pred_mean = weight_fn(p_clip)
    if abs(pred_mean - target_mean) <= 1e-12:
        return weight_fn((y - p_clip) ** 2), 0.0
    logits = logit(p_clip)
    result = minimize_scalar(
        lambda delta: (weight_fn(expit(logits + delta)) - target_mean) ** 2,
        bounds=(-8.0, 8.0),
        method="bounded",
    )
    delta = float(result.x)
    recal = expit(logits + delta)
    return weight_fn((y - recal) ** 2), delta


