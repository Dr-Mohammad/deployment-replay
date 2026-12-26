"""Deployment-replay certificates: loss identity, no look-ahead, coverage."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import norm

from preflight.replay import (
    BRIER,
    LOG,
    Look,
    decision_loss,
    forecast_look,
    path_bounds,
    replay_hospital,
    replay_table,
    single_look_bound,
)

LOSSES = [BRIER, LOG, decision_loss(0.2)]


@pytest.mark.parametrize("loss", LOSSES, ids=lambda loss: loss.name)
def test_loss_split_is_exact(loss):
    p = np.linspace(0.01, 0.99, 50)
    for y in (0.0, 1.0):
        split = loss.expected(p) + (y - p) * loss.slope(p)
        np.testing.assert_allclose(split, loss.value(np.full(50, y), p), atol=1e-12)


def test_named_losses_have_their_usual_values():
    p = np.array([0.1, 0.3])
    np.testing.assert_allclose(BRIER.value(np.array([0, 1]), p), [0.01, 0.49])
    np.testing.assert_allclose(LOG.value(np.array([0, 1]), p), [-np.log(0.9), -np.log(0.3)])
    np.testing.assert_allclose(decision_loss(0.2).value(np.array([0, 1]), p), [0.0, 0.0])
    np.testing.assert_allclose(decision_loss(0.2).value(np.array([1, 0]), p), [0.8, 0.2])


@pytest.mark.parametrize("loss", LOSSES, ids=lambda loss: loss.name)
def test_expected_and_variance_match_the_bernoulli_moments(loss):
    p = np.array([0.05, 0.25, 0.8])
    l0, l1 = loss.value(np.zeros(3), p), loss.value(np.ones(3), p)
    mean = (1 - p) * l0 + p * l1
    np.testing.assert_allclose(loss.expected(p), mean)
    np.testing.assert_allclose(loss.variance(p), (1 - p) * (l0 - mean) ** 2 + p * (l1 - mean) ** 2)


def test_features_ignore_outcomes_not_yet_known():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.05, 0.9, 300)
    y = (rng.random(300) < p).astype(float)
    look = Look(seen=100, labels=40)
    changed = y.copy()
    changed[40:] = 1 - changed[40:]
    a = replay_hospital(p, y, BRIER, look, 100)
    b = replay_hospital(p, changed, BRIER, look, 100)
    for name in ("expected", "mean_p", "excess", "n_labels", "label_loss", "unit_variance"):
        assert getattr(a, name) == getattr(b, name)
    assert a.target != b.target


def test_target_uses_the_next_known_outcomes_after_the_look():
    p = np.full(12, 0.5)
    y = np.array([0, 1, 0, 1, np.nan, 1, 1, np.nan, 0, 1, 0, 0], dtype=float)
    r = replay_hospital(p, y, decision_loss(0.6), Look(seen=4, labels=2), 3)
    # patients 5, 6 and 8: two missed events at cost 0.4 and one true negative
    assert r.target == pytest.approx(0.8 / 3)
    assert r.n_labels == 2
    assert np.isnan(replay_hospital(p, y, BRIER, Look(4, 2), 7).target)


def test_unknown_early_outcomes_are_not_counted():
    r = replay_hospital(np.full(6, 0.3), np.array([np.nan, 1, 0, 0, 1, 0.0]), BRIER, Look(3, 2), 2)
    assert r.n_labels == 1
    assert r.excess == pytest.approx(0.7 * 0.4)
    assert r.label_loss == pytest.approx(0.49)


@pytest.mark.parametrize("seen,labels", [(0, 0), (5, 6), (5, -1)])
def test_invalid_looks_are_refused(seen, labels):
    with pytest.raises(ValueError):
        Look(seen, labels)


def _network(rng, n_hospitals, needed):
    """Hospitals whose miscalibration grows with size and whose patients are autocorrelated."""
    out = []
    for _ in range(n_hospitals):
        size = needed + int(rng.exponential(300))
        shift = rng.normal(0, 0.4) + 0.4 * np.log(size / needed)
        lp = rng.normal(rng.normal(-1.2, 0.5), 1.0, size)
        drift = np.cumsum(rng.normal(0, 0.03, size))
        p = 1 / (1 + np.exp(-lp))
        y = (rng.random(size) < 1 / (1 + np.exp(-lp - shift - drift))).astype(float)
        out.append((p, y))
    return out


def test_coverage_with_size_dependent_error_and_dependent_patients():
    """Exact split-conformal coverage without size-ignorability or independent patients."""
    looks, horizon, alpha = (Look(50, 0), Look(150, 100)), 50, 0.1
    hits_single, hits_path = [], []
    for rep in range(60):
        rng = np.random.default_rng([11, rep])
        hospitals = _network(rng, 200, 200)
        fit, cal, new = np.arange(60), np.arange(60, 159), np.arange(159, 200)
        tables = {k: replay_table(hospitals, BRIER, k, horizon) for k in looks}
        targets = {k: t.target for k, t in tables.items()}
        forecasts = {k: forecast_look(t, fit) for k, t in tables.items()}
        u = single_look_bound(forecasts[looks[0]], targets[looks[0]], cal, alpha)
        hits_single.append((targets[looks[0]] <= u)[new].mean())
        path = path_bounds(forecasts, targets, cal, alpha)
        hits_path.append(np.all([targets[k] <= path[k] for k in looks], axis=0)[new].mean())
    # 99 calibration hospitals give exactly 0.90; the standard error is about 0.007
    assert abs(np.mean(hits_single) - 0.9) < 0.025
    assert abs(np.mean(hits_path) - 0.9) < 0.025


def test_bounds_do_not_use_the_new_hospitals_target():
    rng = np.random.default_rng(3)
    hospitals = _network(rng, 80, 200)
    table = replay_table(hospitals, BRIER, Look(50, 0), 50)
    fit, cal = np.arange(30), np.arange(30, 70)
    forecast = forecast_look(table, fit)
    u = single_look_bound(forecast, table.target, cal, 0.1)
    altered = table.target.copy()
    altered[70:] = np.nan
    np.testing.assert_array_equal(u, single_look_bound(forecast, altered, cal, 0.1))


@pytest.mark.parametrize("m", [50, 200, 1000])
def test_whole_hospital_calibration_shortfall_matches_the_formula(m):
    """Proposition 3 of paper/jbi_v2/THEORY.md, checked by simulation."""
    tau, sigma, big_n, z = 0.02, 0.25, 500, norm.ppf(0.9)
    rng = np.random.default_rng([5, m])
    mu = rng.normal(0.15, tau, 200_000)
    bound = np.quantile(mu + rng.normal(0, sigma / big_n**0.5, mu.size), 0.9)
    target = rng.normal(0.15, tau, mu.size) + rng.normal(0, sigma / m**0.5, mu.size)
    theory = norm.cdf(z * np.sqrt((tau**2 + sigma**2 / big_n) / (tau**2 + sigma**2 / m)))
    assert (target <= bound).mean() == pytest.approx(theory, abs=0.004)
    assert (theory < 0.9) == (m < big_n)
