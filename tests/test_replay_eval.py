"""Comparators and re-split evaluation of the replay certificates."""

from __future__ import annotations

import numpy as np
import pytest

from preflight.conformal import conformal_quantile
from preflight.replay import BRIER, Look
from preflight.replay_eval import (
    bootstrap,
    bounds_for_split,
    build_network,
    eligible,
    evaluate,
    local_bound,
    random_effects_bound,
    split_roles,
)

LOOKS = (Look(40, 0), Look(80, 40))


def _hospitals(seed: int, n: int, shift_sd: float = 0.4):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        lp = rng.normal(rng.normal(-1.2, 0.4), 1.0, 200)
        y = rng.random(200) < 1 / (1 + np.exp(-lp - rng.normal(0, shift_sd)))
        out.append((1 / (1 + np.exp(-lp)), y.astype(float)))
    return out


def test_roles_are_disjoint_complete_and_reproducible():
    roles = split_roles(101, 7, 3)
    assert sorted(np.concatenate(roles).tolist()) == list(range(101))
    for a, b in zip(roles, split_roles(101, 7, 3), strict=True):
        np.testing.assert_array_equal(a, b)


def test_eligibility_counts_only_known_outcomes_after_the_last_look():
    p, y = np.full(130, 0.2), np.zeros(130)
    assert eligible(p, y, LOOKS, 50)
    y[100] = np.nan
    assert not eligible(p, y, LOOKS, 50)
    assert not eligible(p[:80], np.zeros(80), LOOKS, 1)


def test_no_bound_reads_outcomes_of_evaluation_hospitals_after_the_look():
    hospitals = _hospitals(1, 90)
    fit, cal, new = split_roles(90, 1, 0)
    changed = list(hospitals)
    for i in new:
        p, y = hospitals[i]
        y = y.copy()
        y[80:] = 1 - y[80:]
        changed[i] = (p, y)
    a = bounds_for_split(build_network(hospitals, BRIER, LOOKS, 50), fit, cal, 0.1)
    b = bounds_for_split(build_network(changed, BRIER, LOOKS, 50), fit, cal, 0.1)
    for method, by_look in a.items():
        for look, bound in by_look.items():
            np.testing.assert_array_equal(bound[new], b[method][look][new], err_msg=method)


def test_constant_comparators_are_plain_conformal_quantiles():
    net = build_network(_hospitals(2, 90), BRIER, LOOKS, 50)
    fit, cal, _ = split_roles(90, 2, 0)
    bounds = bounds_for_split(net, fit, cal, 0.1)
    table = net.tables[LOOKS[0]]
    assert bounds["replay_constant"][LOOKS[0]][0] == conformal_quantile(table.target[cal], 0.1)
    assert bounds["whole_constant"][LOOKS[0]][0] == conformal_quantile(net.whole_error[cal], 0.1)


def test_parametric_comparators_cover_when_their_model_holds():
    """A comparator that failed on easy data would make the new method look good for free."""
    net = build_network(_hospitals(3, 1500), BRIER, LOOKS, 100)
    learn = np.arange(700)
    for look in LOOKS:
        table = net.tables[look]
        hit = table.target[700:] <= random_effects_bound(table, learn, 0.1)[700:]
        assert 0.86 < hit.mean() < 0.94
    late = net.tables[LOOKS[1]]
    assert 0.83 < (late.target <= local_bound(late, 0.1)).mean() < 0.93


def test_evaluate_and_bootstrap_report_the_same_methods():
    net = build_network(_hospitals(4, 80), BRIER, LOOKS, 50)
    point = evaluate(net, 0.1, 3, 5)
    draws = bootstrap(net, 0.1, 4, 2, 5)
    assert {"|".join(k) for k in draws} == set(point)
    assert all(v.shape == (4, 2) for v in draws.values())
    assert point["path|all"]["coverage"] == pytest.approx(0.9, abs=0.15)
