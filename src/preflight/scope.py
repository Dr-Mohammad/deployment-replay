"""Conformal scope check for label-free hospital features ``Z_new``.

A new hospital can be outside the population in which the certificate was
calibrated. We compute a conformal novelty p-value from a robust Mahalanobis
distance against the calibration hospitals (set C):

1. fit a robust centre (coordinate median) and robust covariance (minimum
   covariance determinant, with a diagonal-MAD fallback) on set C;
2. for a new hospital ``Z_new``, compute ``d_new`` and the calibration
   distances ``d_i``;
3. ``p = (1 + #{i: d_i >= d_new}) / (n_C + 1)``.

Abstain ("outside certificate scope") when ``p < threshold`` (default 0.05).
The scope check uses only label-free features, so it is label-blind.
"""

from __future__ import annotations

import numpy as np
from sklearn.covariance import MinCovDet
from sklearn.impute import SimpleImputer


def _as_2d(Z: np.ndarray) -> np.ndarray:
    array = np.asarray(Z, dtype=float)
    if array.ndim == 1:
        array = array.reshape(1, -1)
    if array.ndim != 2:
        raise ValueError("Z must be a 2D array of shape (n_hospitals, n_features)")
    return array


class ScopeCheck:
    """Conformal novelty test using robust Mahalanobis distance."""

    def __init__(self, threshold: float = 0.05, seed: int = 20261215) -> None:
        if not 0.0 < threshold < 1.0:
            raise ValueError("threshold must be in (0, 1)")
        self.threshold = float(threshold)
        self.seed = int(seed)
        self.imputer_: SimpleImputer | None = None
        self.center_: np.ndarray | None = None
        self.precision_: np.ndarray | None = None
        self.calibration_distances_: np.ndarray | None = None
        self.n_features_in_: int | None = None
        self.robust_fallback_: bool = False

    def _fit_robust_covariance(self, X: np.ndarray) -> None:
        n, d = X.shape
        self.center_ = np.median(X, axis=0)
        # Minimum covariance determinant needs enough distinct rows.
        try:
            if n >= d + 2:
                support = min(0.75, max(0.5, (d + 2) / n))
                mcd = MinCovDet(support_fraction=support, random_state=self.seed)
                mcd.fit(X)
                cov = np.asarray(mcd.covariance_, dtype=float)
                if np.all(np.isfinite(cov)):
                    self.center_ = np.asarray(mcd.location_, dtype=float)
                    self.precision_ = np.linalg.pinv(cov)
                    self.robust_fallback_ = False
                    return
        except (ValueError, np.linalg.LinAlgError):
            pass
        # Diagonal MAD fallback, always positive definite after flooring.
        mad = np.median(np.abs(X - self.center_), axis=0) * 1.4826
        scale = np.where(np.isfinite(mad) & (mad > 1e-9), mad, 1.0)
        self.precision_ = np.diag(1.0 / (scale**2))
        self.robust_fallback_ = True

    def _distances(self, Z: np.ndarray) -> np.ndarray:
        if self.imputer_ is None or self.center_ is None or self.precision_ is None:
            raise RuntimeError("ScopeCheck must be fitted before use")
        Z_array = _as_2d(Z)
        if self.n_features_in_ is not None and Z_array.shape[1] != self.n_features_in_:
            raise ValueError("Z has a different number of features than during fit")
        imputed = self.imputer_.transform(Z_array)
        centered = imputed - self.center_
        squared = np.einsum("ij,jk,ik->i", centered, self.precision_, centered)
        return np.sqrt(np.clip(squared, 0.0, None))

    def fit(self, Z_cal: np.ndarray) -> ScopeCheck:
        Z_array = _as_2d(Z_cal)
        if Z_array.shape[0] < 2:
            raise ValueError("ScopeCheck needs at least two calibration hospitals")
        self.n_features_in_ = int(Z_array.shape[1])
        self.imputer_ = SimpleImputer(strategy="median")
        X = self.imputer_.fit_transform(Z_array)
        # Replace any still-non-finite columns (all-NaN in calibration) with 0.
        if not np.all(np.isfinite(X)):
            X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
            self.imputer_.statistics_ = np.where(
                np.isfinite(self.imputer_.statistics_), self.imputer_.statistics_, 0.0
            )
        self._fit_robust_covariance(X)
        self.calibration_distances_ = self._distances(Z_array)
        return self

    def distances(self, Z_new: np.ndarray) -> np.ndarray:
        return self._distances(Z_new)

    def p_values(self, Z_new: np.ndarray) -> np.ndarray:
        if self.calibration_distances_ is None:
            raise RuntimeError("ScopeCheck must be fitted before computing p-values")
        new_distances = self._distances(Z_new)
        calibration = self.calibration_distances_
        n_cal = calibration.size
        counts = (calibration[None, :] >= new_distances[:, None]).sum(axis=1)
        return (1.0 + counts) / (n_cal + 1.0)

    def abstain(self, Z_new: np.ndarray) -> np.ndarray:
        """Boolean mask: True means outside certificate scope (abstain)."""
        return self.p_values(Z_new) < self.threshold


