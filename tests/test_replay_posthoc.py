"""Post hoc extensions of the replay certificates, on synthetic hospitals only."""

from __future__ import annotations

import numpy as np
from scipy.stats import t

from preflight.replay import BRIER, Look, forecast_look, replay_table, single_look_bound
from preflight.replay_eval import random_effects_bound, split_roles
from preflight.replay_posthoc import (
    bootstrap_coverage,
    coverage,
    delayed_table,
    group_bound,
    random_effects_forecast,
    wrapped_random_effects,
)


def _hospitals(seed: int, n: int, size: int = 200):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        lp = rng.normal(rng.normal(-1.2, 0.4), 1.0, size)
        y = rng.random(size) < 1 / (1 + np.exp(-lp - rng.normal(0, 0.4)))
        out.append((1 / (1 + np.exp(-lp)), y.astype(float)))
    return out


def test_random_effects_forecast_rebuilds_the_plain_bound():
    table = replay_table(_hospitals(1, 60), BRIER, Look(80, 40), 50)
    fit = np.arange(40)
    f = random_effects_forecast(table, fit)
    for alpha in (0.05, 0.10, 0.25):
        np.testing.assert_allclose(f.centre + t.ppf(1 - alpha, 39) * f.scale,
                                   random_effects_bound(table, fit, alpha))


def test_wrapped_bound_covers_with_exchangeable_hospitals():
    table = replay_table(_hospitals(2, 400), BRIER, Look(80, 40), 50)
    out = coverage(table.target,
                   lambda b, c: {"w": wrapped_random_effects(table, b, c, 0.1)}, 5, 40)
    assert 0.87 < out["w"]["all"][0] < 0.95


def test_group_calibration_equals_plain_with_one_group_and_is_infinite_when_tiny():
    table = replay_table(_hospitals(3, 60), BRIER, Look(40, 0), 50)
    fit, cal, _ = split_roles(60, 1, 0)
    one = group_bound(table, fit, cal, np.ones(60, int), 0.1)
    np.testing.assert_allclose(
        one, single_look_bound(forecast_look(table, fit), table.target, cal, 0.1))
    groups = np.ones(60, int)
    groups[cal[:3]] = 2
    assert np.isinf(group_bound(table, fit, cal, groups, 0.1)[cal[0]])


def test_delay_uses_only_patients_discharged_before_the_look():
    p, y = np.full(30, 0.2), np.zeros(30)
    y[:10] = 1
    admitted = np.arange(30)
    discharged = admitted + 5.0
    discharged[0] = np.inf
    table = delayed_table([(p, y, admitted, discharged)], BRIER, 20, 10)
    assert table.n_labels[0] == 13  # admissions 1 to 13 left before day 19
    changed = y.copy()
    changed[[0, *range(14, 20)]] = 1 - changed[[0, *range(14, 20)]]
    again = delayed_table([(p, changed, admitted, discharged)], BRIER, 20, 10)
    assert table.excess[0] == again.excess[0]


def test_delay_without_delay_equals_the_plain_replay():
    hospitals = _hospitals(4, 5)
    day = np.arange(200)
    delayed = delayed_table([(p, y, day, day - 1.0) for p, y in hospitals], BRIER, 80, 50)
    plain = replay_table(hospitals, BRIER, Look(80, 80), 50)
    for name in ("expected", "mean_p", "excess", "n_labels", "target", "unit_variance"):
        np.testing.assert_allclose(getattr(delayed, name), getattr(plain, name))


def test_coverage_counts_copies_and_bootstrap_is_reproducible():
    target = np.linspace(0, 1, 40)

    def bounds(fit, cal):
        return {"replay": np.full(40, 0.5)}

    groups = {"half": (target > 0.5).astype(int)}
    out = coverage(target, bounds, 1, 10, groups, np.ones(40, int))
    assert out == coverage(target, bounds, 1, 10, groups)
    assert out["replay"]["half_0"][0] == 1.0 and out["replay"]["half_1"][0] == 0.0
    assert (bootstrap_coverage(target, bounds, 1, 3, 2, groups)
            == bootstrap_coverage(target, bounds, 1, 3, 2, groups))
