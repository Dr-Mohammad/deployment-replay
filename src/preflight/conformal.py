"""Hospital-level split conformal certificates.

The unit of exchangeability is the hospital. Set B (forecaster hospitals) fits
``g(Z_h)``; set C (calibration hospitals) supplies residuals
``s_h = e_h - g(Z_h)``; a new hospital receives ``U = g(Z_new) + q`` where ``q``
is the split-conformal quantile at level ``1 - alpha``.
"""

from __future__ import annotations

import copy
from collections.abc import Sequence
from decimal import ROUND_CEILING, Decimal
from typing import Protocol, runtime_checkable

import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


@runtime_checkable
class Forecaster(Protocol):
    """Minimal forecaster interface used by the conformal wrappers."""

    def fit(self, Z: np.ndarray, y: np.ndarray) -> Forecaster: ...

    def predict(self, Z: np.ndarray) -> np.ndarray: ...


def _as_2d(Z: np.ndarray) -> np.ndarray:
    array = np.asarray(Z, dtype=float)
    if array.ndim == 1:
        array = array.reshape(1, -1)
    if array.ndim != 2:
        raise ValueError("Z must be a 2D array of shape (n_hospitals, n_features)")
    return array


def _as_1d(values: np.ndarray, n_rows: int, name: str) -> np.ndarray:
    array = np.asarray(values, dtype=float).reshape(-1)
    if array.shape[0] != n_rows:
        raise ValueError(f"{name} must have one value per hospital row")
    return array


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Split-conformal quantile: the ``ceil((n+1)(1-alpha))``-th smallest score.

    Returns ``inf`` when that rank exceeds ``n`` (too few calibration units).
    The rank is computed with decimal arithmetic so boundary cases such as
    ``(n+1)(1-alpha) = 9`` are exact.
    """
    array = np.asarray(scores, dtype=float).reshape(-1)
    if array.size == 0:
        raise ValueError("Calibration scores must be non-empty")
    if not np.all(np.isfinite(array)):
        raise ValueError("Calibration scores must be finite")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    n = array.size
    level = (Decimal(n + 1) * (Decimal(1) - Decimal(str(alpha)))).to_integral_value(
        rounding=ROUND_CEILING
    )
    rank = int(level)
    if rank > n:
        return float("inf")
    return float(np.sort(array)[rank - 1])


class FeatureForecaster:
    """Use one column of ``Z`` directly as the forecast ``g``."""

    def __init__(self, feature_index: int = 0) -> None:
        if feature_index < 0:
            raise ValueError("feature_index must be non-negative")
        self.feature_index = int(feature_index)
        self.n_features_in_: int | None = None

    def fit(self, Z: np.ndarray, y: np.ndarray) -> FeatureForecaster:
        Z_array = _as_2d(Z)
        _as_1d(y, Z_array.shape[0], "y")
        if self.feature_index >= Z_array.shape[1]:
            raise ValueError("feature_index exceeds the number of columns in Z")
        self.n_features_in_ = Z_array.shape[1]
        return self

    def predict(self, Z: np.ndarray) -> np.ndarray:
        Z_array = _as_2d(Z)
        if self.n_features_in_ is not None and Z_array.shape[1] != self.n_features_in_:
            raise ValueError("Z has a different number of features than during fit")
        if self.feature_index >= Z_array.shape[1]:
            raise ValueError("feature_index exceeds the number of columns in Z")
        return Z_array[:, self.feature_index].astype(float, copy=True)


class StructuralForecaster(FeatureForecaster):
    """Structural baseline ``g(Z_h) = D_h`` (CPD RMS by default)."""

    def __init__(self, cpd_index: int = 0) -> None:
        super().__init__(feature_index=cpd_index)


class SelfConfidenceForecaster(FeatureForecaster):
    """Self-confidence baseline ``g(Z_h) = sqrt(mean_h[p(1-p)])``.

    ``variance_index`` points to the column holding patient-weighted mean
    ``p(1-p)`` for the full model F.
    """

    def __init__(self, variance_index: int) -> None:
        super().__init__(feature_index=variance_index)

    def predict(self, Z: np.ndarray) -> np.ndarray:
        variance = super().predict(Z)
        return np.sqrt(np.clip(variance, 0.0, None))


DEFAULT_RIDGE_CV_ALPHAS: tuple[float, ...] = (0.5, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0)


class _BaseRidgeForecaster:
    """Shared bounded-feature ridge regression base (at most 8 features, fitted on B only)."""

    def __init__(
        self,
        feature_indices: Sequence[int] | None = None,
        max_features: int = 8,
    ) -> None:
        if not 1 <= max_features <= 8:
            raise ValueError("max_features must be between 1 and 8")
        self.feature_indices = None if feature_indices is None else list(feature_indices)
        self.max_features = int(max_features)
        self.pipeline_: Pipeline | None = None
        self.selected_features_: list[int] | None = None
        self.n_features_in_: int | None = None

    def _build_estimator(self, n_samples: int) -> object:
        raise NotImplementedError

    def _resolve_features(self, n_cols: int) -> list[int]:
        if self.feature_indices is None:
            if n_cols > self.max_features:
                raise ValueError(
                    "Z has more features than max_features; specify feature_indices explicitly"
                )
            return list(range(n_cols))
        selected = list(self.feature_indices)
        if not selected:
            raise ValueError("feature_indices must be non-empty")
        if len(set(selected)) != len(selected):
            raise ValueError("feature_indices must not contain duplicates")
        if len(selected) > self.max_features:
            raise ValueError("At most max_features (<= 8) features may be used")
        if min(selected) < 0 or max(selected) >= n_cols:
            raise ValueError("feature_indices out of range for Z")
        return selected

    def fit(self, Z: np.ndarray, y: np.ndarray) -> _BaseRidgeForecaster:
        Z_array = _as_2d(Z)
        y_array = _as_1d(y, Z_array.shape[0], "y")
        if not np.all(np.isfinite(y_array)):
            raise ValueError("y must be finite")
        selected = self._resolve_features(Z_array.shape[1])
        self.selected_features_ = selected
        self.n_features_in_ = Z_array.shape[1]
        self.pipeline_ = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("ridge", self._build_estimator(int(y_array.size))),
            ]
        )
        self.pipeline_.fit(Z_array[:, selected], y_array)
        return self

    def predict(self, Z: np.ndarray) -> np.ndarray:
        if self.pipeline_ is None or self.selected_features_ is None:
            raise RuntimeError(f"{type(self).__name__} must be fitted before predict")
        Z_array = _as_2d(Z)
        if self.n_features_in_ is not None and Z_array.shape[1] != self.n_features_in_:
            raise ValueError("Z has a different number of features than during fit")
        return np.asarray(self.pipeline_.predict(Z_array[:, self.selected_features_]), dtype=float)


class RidgeForecaster(_BaseRidgeForecaster):
    """Fixed-penalty ridge regression on at most eight label-free hospital features.

    Imputation, scaling and ridge coefficients are fitted only on the rows
    passed to :meth:`fit` (set B in the conformal split).
    """

    def __init__(
        self,
        feature_indices: Sequence[int] | None = None,
        max_features: int = 8,
        ridge_alpha: float = 1.0,
    ) -> None:
        super().__init__(feature_indices=feature_indices, max_features=max_features)
        if ridge_alpha < 0.0:
            raise ValueError("ridge_alpha must be non-negative")
        self.ridge_alpha = float(ridge_alpha)

    def _build_estimator(self, n_samples: int) -> Ridge:
        return Ridge(alpha=self.ridge_alpha)


class RidgeCVForecaster(_BaseRidgeForecaster):
    """GCV/LOOCV-tuned ridge regression on at most eight label-free features.

    Reduces variance relative to fixed ``alpha = 1.0`` when set B contains few
    hospitals relative to the predictor count. Falls back to median alpha if
    ``n_samples < 3``.
    """

    def __init__(
        self,
        feature_indices: Sequence[int] | None = None,
        max_features: int = 8,
        ridge_alphas: Sequence[float] = DEFAULT_RIDGE_CV_ALPHAS,
    ) -> None:
        super().__init__(feature_indices=feature_indices, max_features=max_features)
        alphas = tuple(float(a) for a in ridge_alphas)
        if not alphas or any(a <= 0.0 or not np.isfinite(a) for a in alphas):
            raise ValueError("ridge_alphas must be a non-empty sequence of positive numbers")
        self.ridge_alphas = alphas

    def _build_estimator(self, n_samples: int) -> Ridge | RidgeCV:
        if n_samples < 3:
            return Ridge(alpha=float(np.median(self.ridge_alphas)))
        return RidgeCV(alphas=np.asarray(self.ridge_alphas, dtype=float))


class SplitConformalUpper:
    """Upper certificate ``U_new = g(Z_new) + q`` for a non-negative error target."""

    def __init__(self, forecaster: Forecaster, alpha: float = 0.10) -> None:
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must be in (0, 1)")
        self.forecaster = forecaster
        self.alpha = float(alpha)
        self.forecaster_: Forecaster | None = None
        self.q_: float | None = None
        self.n_fit_: int | None = None
        self.n_calibration_: int | None = None
        self.n_features_in_: int | None = None

    def fit(
        self,
        Z_fit: np.ndarray,
        e_fit: np.ndarray,
        Z_cal: np.ndarray,
        e_cal: np.ndarray,
    ) -> SplitConformalUpper:
        Z_fit_array = _as_2d(Z_fit)
        Z_cal_array = _as_2d(Z_cal)
        if Z_fit_array.shape[1] != Z_cal_array.shape[1]:
            raise ValueError("Z_fit and Z_cal must have the same number of features")
        e_fit_array = _as_1d(e_fit, Z_fit_array.shape[0], "e_fit")
        e_cal_array = _as_1d(e_cal, Z_cal_array.shape[0], "e_cal")
        if Z_fit_array.shape[0] == 0 or Z_cal_array.shape[0] == 0:
            raise ValueError("Both forecaster and calibration sets must be non-empty")
        fitted = copy.deepcopy(self.forecaster)
        fitted.fit(Z_fit_array, e_fit_array)
        cal_predictions = np.asarray(fitted.predict(Z_cal_array), dtype=float).reshape(-1)
        if cal_predictions.shape[0] != e_cal_array.shape[0]:
            raise ValueError("Forecaster returned the wrong number of calibration predictions")
        scores = e_cal_array - cal_predictions
        self.forecaster_ = fitted
        self.q_ = conformal_quantile(scores, self.alpha)
        self.n_fit_ = int(Z_fit_array.shape[0])
        self.n_calibration_ = int(Z_cal_array.shape[0])
        self.n_features_in_ = int(Z_fit_array.shape[1])
        return self

    def predict_upper(self, Z_new: np.ndarray) -> np.ndarray:
        if self.forecaster_ is None or self.q_ is None:
            raise RuntimeError("SplitConformalUpper must be fitted before predict_upper")
        Z_array = _as_2d(Z_new)
        if self.n_features_in_ is not None and Z_array.shape[1] != self.n_features_in_:
            raise ValueError("Z_new has a different number of features than during fit")
        predictions = np.asarray(self.forecaster_.predict(Z_array), dtype=float).reshape(-1)
        if predictions.shape[0] != Z_array.shape[0]:
            raise ValueError("Forecaster returned the wrong number of predictions")
        return predictions + self.q_


class SplitConformalLower:
    """Lower certificate ``L_new = g(Z_new) - q`` (used for AUROC bounds)."""

    def __init__(self, forecaster: Forecaster, alpha: float = 0.10) -> None:
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must be in (0, 1)")
        self.forecaster = forecaster
        self.alpha = float(alpha)
        self.forecaster_: Forecaster | None = None
        self.q_: float | None = None
        self.n_features_in_: int | None = None

    def fit(
        self,
        Z_fit: np.ndarray,
        e_fit: np.ndarray,
        Z_cal: np.ndarray,
        e_cal: np.ndarray,
    ) -> SplitConformalLower:
        Z_fit_array = _as_2d(Z_fit)
        Z_cal_array = _as_2d(Z_cal)
        if Z_fit_array.shape[1] != Z_cal_array.shape[1]:
            raise ValueError("Z_fit and Z_cal must have the same number of features")
        e_fit_array = _as_1d(e_fit, Z_fit_array.shape[0], "e_fit")
        e_cal_array = _as_1d(e_cal, Z_cal_array.shape[0], "e_cal")
        fitted = copy.deepcopy(self.forecaster)
        fitted.fit(Z_fit_array, e_fit_array)
        cal_predictions = np.asarray(fitted.predict(Z_cal_array), dtype=float).reshape(-1)
        scores = cal_predictions - e_cal_array
        self.forecaster_ = fitted
        self.q_ = conformal_quantile(scores, self.alpha)
        self.n_features_in_ = int(Z_fit_array.shape[1])
        return self

    def predict_lower(self, Z_new: np.ndarray) -> np.ndarray:
        if self.forecaster_ is None or self.q_ is None:
            raise RuntimeError("SplitConformalLower must be fitted before predict_lower")
        Z_array = _as_2d(Z_new)
        if self.n_features_in_ is not None and Z_array.shape[1] != self.n_features_in_:
            raise ValueError("Z_new has a different number of features than during fit")
        predictions = np.asarray(self.forecaster_.predict(Z_array), dtype=float).reshape(-1)
        return predictions - self.q_


class SplitConformalUpperNormalised:
    """Normalised upper certificate ``U = g(Z_new) + q * scale_new``.

    Scores are ``(e_h - g(Z_h)) / scale_h``. The scale is supplied by the caller
    (for example a function of patient count and mean predicted risk) and must
    be positive; it is label-free.
    """

    def __init__(self, forecaster: Forecaster, alpha: float = 0.10) -> None:
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must be in (0, 1)")
        self.forecaster = forecaster
        self.alpha = float(alpha)
        self.forecaster_: Forecaster | None = None
        self.q_: float | None = None
        self.n_features_in_: int | None = None

    def fit(
        self,
        Z_fit: np.ndarray,
        e_fit: np.ndarray,
        Z_cal: np.ndarray,
        e_cal: np.ndarray,
        scale_cal: np.ndarray,
    ) -> SplitConformalUpperNormalised:
        Z_fit_array = _as_2d(Z_fit)
        Z_cal_array = _as_2d(Z_cal)
        if Z_fit_array.shape[1] != Z_cal_array.shape[1]:
            raise ValueError("Z_fit and Z_cal must have the same number of features")
        e_fit_array = _as_1d(e_fit, Z_fit_array.shape[0], "e_fit")
        e_cal_array = _as_1d(e_cal, Z_cal_array.shape[0], "e_cal")
        scale_array = _as_1d(scale_cal, Z_cal_array.shape[0], "scale_cal")
        if not np.all(np.isfinite(scale_array)) or np.any(scale_array <= 0.0):
            raise ValueError("scale_cal must be finite and strictly positive")
        fitted = copy.deepcopy(self.forecaster)
        fitted.fit(Z_fit_array, e_fit_array)
        cal_predictions = np.asarray(fitted.predict(Z_cal_array), dtype=float).reshape(-1)
        scores = (e_cal_array - cal_predictions) / scale_array
        self.forecaster_ = fitted
        self.q_ = conformal_quantile(scores, self.alpha)
        self.n_features_in_ = int(Z_fit_array.shape[1])
        return self

    def predict_upper(self, Z_new: np.ndarray, scale_new: np.ndarray) -> np.ndarray:
        if self.forecaster_ is None or self.q_ is None:
            raise RuntimeError("SplitConformalUpperNormalised must be fitted before predict_upper")
        Z_array = _as_2d(Z_new)
        scale_array = _as_1d(scale_new, Z_array.shape[0], "scale_new")
        if not np.all(np.isfinite(scale_array)) or np.any(scale_array <= 0.0):
            raise ValueError("scale_new must be finite and strictly positive")
        if self.n_features_in_ is not None and Z_array.shape[1] != self.n_features_in_:
            raise ValueError("Z_new has a different number of features than during fit")
        predictions = np.asarray(self.forecaster_.predict(Z_array), dtype=float).reshape(-1)
        return predictions + self.q_ * scale_array


class SplitConformalInterval:
    """Two-sided conformal interval, e.g. for the observed/expected ratio.

    Two one-sided split-conformal bounds are calibrated at ``alpha / 2`` each:
    ``L = g - q_low`` and ``U = g + q_up``, giving marginal coverage at least
    ``1 - alpha`` by the union bound. Uses the same forecaster/calibration
    hospitals as the upper certificate.
    """

    def __init__(self, forecaster: Forecaster, alpha: float = 0.10) -> None:
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must be in (0, 1)")
        self.forecaster = forecaster
        self.alpha = float(alpha)
        self.forecaster_: Forecaster | None = None
        self.q_lower_: float | None = None
        self.q_upper_: float | None = None
        self.n_features_in_: int | None = None

    def fit(
        self,
        Z_fit: np.ndarray,
        y_fit: np.ndarray,
        Z_cal: np.ndarray,
        y_cal: np.ndarray,
    ) -> SplitConformalInterval:
        Z_fit_array = _as_2d(Z_fit)
        Z_cal_array = _as_2d(Z_cal)
        if Z_fit_array.shape[1] != Z_cal_array.shape[1]:
            raise ValueError("Z_fit and Z_cal must have the same number of features")
        y_fit_array = _as_1d(y_fit, Z_fit_array.shape[0], "y_fit")
        y_cal_array = _as_1d(y_cal, Z_cal_array.shape[0], "y_cal")
        if Z_fit_array.shape[0] == 0 or Z_cal_array.shape[0] == 0:
            raise ValueError("Both forecaster and calibration sets must be non-empty")
        fitted = copy.deepcopy(self.forecaster)
        fitted.fit(Z_fit_array, y_fit_array)
        cal_predictions = np.asarray(fitted.predict(Z_cal_array), dtype=float).reshape(-1)
        if cal_predictions.shape[0] != y_cal_array.shape[0]:
            raise ValueError("Forecaster returned the wrong number of calibration predictions")
        half_alpha = self.alpha / 2.0
        self.forecaster_ = fitted
        self.q_lower_ = conformal_quantile(cal_predictions - y_cal_array, half_alpha)
        self.q_upper_ = conformal_quantile(y_cal_array - cal_predictions, half_alpha)
        self.n_features_in_ = int(Z_fit_array.shape[1])
        return self

    def predict_interval(self, Z_new: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.forecaster_ is None or self.q_lower_ is None or self.q_upper_ is None:
            raise RuntimeError("SplitConformalInterval must be fitted before predict_interval")
        Z_array = _as_2d(Z_new)
        if self.n_features_in_ is not None and Z_array.shape[1] != self.n_features_in_:
            raise ValueError("Z_new has a different number of features than during fit")
        predictions = np.asarray(self.forecaster_.predict(Z_array), dtype=float).reshape(-1)
        if predictions.shape[0] != Z_array.shape[0]:
            raise ValueError("Forecaster returned the wrong number of predictions")
        return predictions - self.q_lower_, predictions + self.q_upper_
