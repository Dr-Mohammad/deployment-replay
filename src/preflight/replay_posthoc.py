"""Post hoc extensions of the replay certificates (not registered).

- ``wrapped_random_effects``: the random-effects forecast and spread, fitted on set B, used
  as the forecast and scale of the replay score. Calibration on set C gives it the
  finite-sample guarantee that the normal model alone does not have.
- ``group_bound``: calibration within groups that are known before deployment.
- ``delayed_table``: the outcomes known at a look are those of patients already discharged,
  not those of the first patients admitted.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import numpy as np
from scipy.stats import t

from preflight.conformal import conformal_quantile
from preflight.replay import (
    Look,
    LookForecast,
    LookTable,
    Loss,
    forecast_look,
    single_look_bound,
)
from preflight.replay_eval import random_effects_bound, split_roles

Delayed = tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]  # p, y, admitted, discharged


def random_effects_forecast(table: LookTable, fit: np.ndarray) -> LookForecast:
    """Centre and prediction spread of the random-effects bound, estimated on ``fit``."""
    level = 0.10
    upper = random_effects_bound(table, fit, level)
    centre = random_effects_bound(table, fit, 0.5)  # the t quantile at one half is zero
    return LookForecast(centre, (upper - centre) / t.ppf(1 - level, fit.size - 1))


def wrapped_random_effects(
    table: LookTable, fit: np.ndarray, cal: np.ndarray, alpha: float
) -> np.ndarray:
    return single_look_bound(random_effects_forecast(table, fit), table.target, cal, alpha)


def group_bound(
    table: LookTable, fit: np.ndarray, cal: np.ndarray, groups: np.ndarray, alpha: float
) -> np.ndarray:
    """Replay bound with one quantile per group; infinite where a group is too small."""
    forecast = forecast_look(table, fit)
    score = forecast.score(table.target)
    q = np.full(score.shape, np.inf)
    for g in np.unique(groups):
        inside = cal[groups[cal] == g]
        if inside.size:
            q[groups == g] = conformal_quantile(score[inside], alpha)
    return forecast.centre + q * forecast.scale


def delayed_table(hospitals: Sequence[Delayed], loss: Loss, seen: int, horizon: int) -> LookTable:
    """Replay at the day of admission ``seen``, knowing outcomes of earlier discharges only.

    The label count then differs between hospitals. ``Look.labels`` only tells the forecast
    that local outcomes are used; hospitals without any have an excess of zero.
    """
    rows = []
    for p, y, admitted, discharged in hospitals:
        past, later = slice(None, seen), np.flatnonzero(~np.isnan(y[seen:]))[:horizon] + seen
        known = (discharged[past] < admitted[seen - 1]) & ~np.isnan(y[past])
        q, out = p[past][known], y[past][known]
        value = loss.value(out, q)
        rows.append((
            loss.expected(p[past]).mean(), p[past].mean(),
            ((out - q) * loss.slope(q)).mean() if q.size else 0.0, q.size,
            value.mean() if q.size else np.nan,
            value.var(ddof=1) if q.size > 1 else np.nan,
            loss.variance(p[past]).mean(),
            loss.value(y[later], p[later]).mean() if later.size == horizon else np.nan))
    columns = [np.array(c, dtype=float) for c in zip(*rows, strict=True)]
    return LookTable(Look(seen, seen), horizon, *columns)


Bounds = Callable[[np.ndarray, np.ndarray], Mapping[str, np.ndarray]]


def coverage(
    target: np.ndarray, bounds: Bounds, seed: int, n_splits: int,
    groups: Mapping[str, np.ndarray] | None = None, count: np.ndarray | None = None,
) -> dict[str, dict[str, tuple[float, float]]]:
    """method -> group -> (coverage, mean bound) over re-splits; ``count`` repeats hospitals.

    ``all`` averages the per-split values, as in the registered evaluation; groups pool the
    evaluation hospitals of all splits.
    """
    n = target.size
    masks = {"all": np.ones(n, bool)}
    for name, values in (groups or {}).items():
        masks |= {f"{name}_{g}": values == g for g in np.unique(values)}
    sums: dict[str, dict[str, list]] = {}
    for i in range(n_splits):
        roles = split_roles(n, seed, i)
        if count is not None:
            roles = tuple(np.repeat(r, count[r]) for r in roles)
        fit, cal, new = roles
        for method, u in bounds(fit, cal).items():
            hit = target <= u
            for g, mask in masks.items():
                inside = new[mask[new]]
                sums.setdefault(method, {}).setdefault(g, []).append(
                    (hit[inside].sum(), u[inside].sum(), inside.size))
    out: dict[str, dict[str, tuple[float, float]]] = {}
    for method, by_group in sums.items():
        out[method] = {}
        for g, values in by_group.items():
            v = np.array(values, dtype=float)
            if g == "all":
                out[method][g] = tuple((v[:, :2] / v[:, 2:]).mean(axis=0).tolist())
            else:
                out[method][g] = tuple((v[:, :2].sum(axis=0) / v[:, 2].sum()).tolist())
    return out


def bootstrap_coverage(
    target: np.ndarray, bounds: Bounds, seed: int, n_splits: int, n_boot: int,
    groups: Mapping[str, np.ndarray] | None = None, stream: int = 0,
) -> list[dict]:
    """Hospital bootstrap of ``coverage``; copies of a hospital share one role."""
    rng = np.random.default_rng([seed, 78, stream])
    return [coverage(target, bounds, seed, n_splits, groups,
                     np.bincount(rng.integers(0, target.size, target.size),
                                 minlength=target.size)) for _ in range(n_boot)]
