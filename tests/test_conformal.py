"""Unit tests for split-conformal quantiles, forecasters and bounds."""

from __future__ import annotations

import numpy as np
import pytest

from preflight.conformal import (
    RidgeForecaster,
    SelfConfidenceForecaster,
    SplitConformalLower,
    SplitConformalUpper,
    SplitConformalUpperNormalised,
    StructuralForecaster,
    conformal_quantile,
)


def test_conformal_quantile_rank_and_infinite_fallback() -> None:
    assert conformal_quantile(np.arange(1, 10), alpha=0.10) == 9.0
    assert np.isinf(conformal_quantile(np.arange(1, 9), alpha=0.10))
    assert np.isinf(conformal_quantile(np.arange(1, 19), alpha=0.05))
    assert conformal_quantile(np.arange(1, 20), alpha=0.05) == 19.0
    # n_C = 19 at alpha = 0.10: ceil(20 * 0.9) = 18 -> 18th smallest score.
    assert conformal_quantile(np.arange(1, 20), alpha=0.10) == 18.0


def test_conformal_quantile_validates_inputs() -> None:
    with pytest.raises(ValueError):
        conformal_quantile(np.array([]), alpha=0.10)
    with pytest.raises(ValueError):
        conformal_quantile(np.array([1.0, np.nan]), alpha=0.10)
    with pytest.raises(ValueError):
        conformal_quantile(np.array([1.0, 2.0]), alpha=1.0)


def test_structural_and_self_confidence_forecasters() -> None:
    Z = np.array([[0.2, 0.09], [0.4, 0.16], [0.1, 0.25]])
    structural = StructuralForecaster(cpd_index=0).fit(Z, np.array([0.2, 0.3, 0.1]))
    assert np.allclose(structural.predict(Z), Z[:, 0])
    self_conf = SelfConfidenceForecaster(variance_index=1).fit(Z, np.array([0.2, 0.3, 0.1]))
    assert np.allclose(self_conf.predict(Z), np.sqrt(Z[:, 1]))


def test_ridge_forecaster_enforces_at_most_eight_features() -> None:
    rng = np.random.default_rng(0)
    Z_nine = rng.normal(size=(12, 9))
    y = rng.normal(size=12)
    with pytest.raises(ValueError):
        RidgeForecaster(max_features=8).fit(Z_nine, y)
    with pytest.raises(ValueError):
        RidgeForecaster(feature_indices=list(range(9)), max_features=8).fit(Z_nine, y)
    fitted = RidgeForecaster(feature_indices=list(range(8)), max_features=8).fit(Z_nine, y)
    assert fitted.predict(Z_nine).shape == (12,)


def test_split_conformal_upper_and_lower() -> None:
    Z_fit = np.array([[0.0], [1.0], [2.0], [3.0]])
    e_fit = np.array([0.1, 0.2, 0.3, 0.4])
    Z_cal = np.arange(9, dtype=float).reshape(-1, 1)
    residuals = np.linspace(-0.10, 0.20, 9)
    e_cal = Z_cal[:, 0] + residuals
    upper = SplitConformalUpper(StructuralForecaster(0), alpha=0.10).fit(
        Z_fit, e_fit, Z_cal, e_cal
    )
    # n_C = 9 -> rank ceil(10 * 0.9) = 9 -> largest residual = 0.20
    assert upper.q_ == pytest.approx(0.20)
    assert np.allclose(upper.predict_upper(np.array([[2.0]])), [2.20])

    lower = SplitConformalLower(StructuralForecaster(0), alpha=0.10).fit(
        Z_fit, e_fit, Z_cal, e_cal
    )
    # scores = g - e = -residual; largest = 0.10
    assert lower.q_ == pytest.approx(0.10)
    assert np.allclose(lower.predict_lower(np.array([[2.0]])), [1.90])


def test_normalised_upper_certificate_uses_positive_scale() -> None:
    Z_fit = np.array([[0.0], [1.0], [2.0]])
    e_fit = np.array([0.1, 0.2, 0.3])
    Z_cal = np.arange(9, dtype=float).reshape(-1, 1)
    e_cal = Z_cal[:, 0] + 0.1
    scale_cal = np.ones(9)
    scale_cal[0] = 2.0
    certificate = SplitConformalUpperNormalised(StructuralForecaster(0), alpha=0.10).fit(
        Z_fit, e_fit, Z_cal, e_cal, scale_cal
    )
    # normalised scores = [0.05, 0.1, ..., 0.1]; rank 9 -> q = 0.1
    assert certificate.q_ == pytest.approx(0.1)
    assert np.allclose(certificate.predict_upper(np.array([[1.0]]), np.array([2.0])), [1.2])
    with pytest.raises(ValueError):
        certificate.predict_upper(np.array([[1.0]]), np.array([0.0]))
