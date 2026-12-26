"""Evaluation of replay certificates against their comparators over hospital re-splits.

Every method bounds the same quantity, the mean loss over the next ``horizon`` patients at
an evaluation hospital, and sees the same information at each look.

Per-look methods (valid at one look at most):

- ``replay``: the single-look replay certificate;
- ``replay_constant``: replay with a constant forecast and additive scores;
- ``whole_constant`` / ``whole_case_mix``: split conformal calibration on each hospital's
  error over all its patients, then applied to the horizon; the second forecasts from the
  expected loss and mean risk, as the submitted certificate does;
- ``random_effects``: normal-theory prediction bound with the between-hospital variance
  estimated on sets B and C, updated by the hospital's own outcomes once it has any;
- ``local``: normal-theory prediction bound from the hospital's own outcomes only.

Path methods (all looks together): ``path`` and ``bonferroni``; ``replay_reused`` checks the
single-look bounds at every look.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.stats import norm, t

from preflight.conformal import conformal_quantile
from preflight.replay import (
    Look,
    LookForecast,
    LookTable,
    Loss,
    forecast_look,
    path_bounds,
    replay_table,
    single_look_bound,
)
from preflight.study2 import ridge

PER_LOOK = ("replay", "replay_constant", "whole_constant", "whole_case_mix", "random_effects",
            "local")
PATH = ("path", "bonferroni", "replay_reused")


@dataclass(frozen=True)
class Network:
    """Replayed hospitals at every look, with their whole-stream error and features."""

    tables: dict[Look, LookTable]
    whole_error: np.ndarray
    whole_features: np.ndarray

    @property
    def size(self) -> int:
        return self.whole_error.size


def eligible(p: np.ndarray, y: np.ndarray, looks: Sequence[Look], horizon: int) -> bool:
    """Whether a full horizon follows the last look."""
    last = max(k.seen for k in looks)
    return p.size > last and int((~np.isnan(y[last:])).sum()) >= horizon


def build_network(
    hospitals: Sequence[tuple[np.ndarray, np.ndarray]],
    loss: Loss,
    looks: Sequence[Look],
    horizon: int,
) -> Network:
    """Replay every hospital; all of them must be ``eligible``."""
    tables = {k: replay_table(hospitals, loss, k, horizon) for k in looks}
    whole = [float(np.nanmean(loss.value(y, p))) for p, y in hospitals]
    features = [[float(loss.expected(p).mean()), float(p.mean())] for p, _ in hospitals]
    return Network(tables, np.array(whole), np.array(features))


def split_roles(
    n: int, seed: int, index: int, fractions: tuple[float, float] = (0.35, 0.40)
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Random B (fit), C (calibrate) and D (evaluate) hospital indices."""
    order = np.random.default_rng([seed, index]).permutation(n)
    b, c = (int(round(f * n)) for f in fractions)
    return order[:b], order[b : b + c], order[b + c :]


def random_effects_bound(table: LookTable, learn: np.ndarray, alpha: float) -> np.ndarray:
    """Normal random-effects prediction bound for the excess loss, updated by local outcomes."""
    gap, noise = table.target - table.expected, table.unit_variance / table.horizon
    mu = float(gap[learn].mean())
    tau2 = max(float(gap[learn].var(ddof=1) - noise[learn].mean()), 0.0)
    centre, spread = np.full(gap.shape, mu), np.full(gap.shape, tau2)
    has = table.n_labels > 0
    if tau2 > 0 and has.any():
        own = table.unit_variance[has] / table.n_labels[has]
        weight = tau2 / (tau2 + own)
        centre[has] = mu + weight * (table.excess[has] - mu)
        spread[has] = tau2 * (1 - weight)
    error = (tau2 + float(noise[learn].mean())) / learn.size
    return table.expected + centre + t.ppf(1 - alpha, learn.size - 1) * np.sqrt(
        spread + noise + error)


def local_bound(table: LookTable, alpha: float) -> np.ndarray:
    """Normal prediction bound for the next patients from the hospital's own outcomes."""
    with np.errstate(invalid="ignore", divide="ignore"):
        se = np.sqrt(table.label_loss_var * (1 / table.n_labels + 1 / table.horizon))
    return table.label_loss + norm.ppf(1 - alpha) * se


def whole_hospital_bounds(
    net: Network, table: LookTable, fit: np.ndarray, cal: np.ndarray, alpha: float
) -> dict[str, np.ndarray]:
    error, x = net.whole_error, net.whole_features
    model = ridge([0, 1]).fit(x[fit], error[fit])
    q = conformal_quantile(error[cal] - model.predict(x[cal]), alpha)
    now = np.column_stack([table.expected, table.mean_p])
    return {
        "whole_constant": np.full(error.shape, conformal_quantile(error[cal], alpha)),
        "whole_case_mix": model.predict(now) + q,
    }


def bounds_for_split(
    net: Network, fit: np.ndarray, cal: np.ndarray, alpha: float
) -> dict[str, dict[Look, np.ndarray]]:
    """Bounds of every method, for every hospital, at every look."""
    out: dict[str, dict[Look, np.ndarray]] = {m: {} for m in PER_LOOK}
    forecasts: dict[Look, LookForecast] = {k: forecast_look(v, fit) for k, v in net.tables.items()}
    targets = {k: v.target for k, v in net.tables.items()}
    learn = np.concatenate([fit, cal])
    for k, table in net.tables.items():
        out["replay"][k] = single_look_bound(forecasts[k], targets[k], cal, alpha)
        out["replay_constant"][k] = np.full(net.size, conformal_quantile(targets[k][cal], alpha))
        out["random_effects"][k] = random_effects_bound(table, learn, alpha)
        for name, bound in whole_hospital_bounds(net, table, fit, cal, alpha).items():
            out[name][k] = bound
        if k.labels:
            out["local"][k] = local_bound(table, alpha)
    out["path"] = path_bounds(forecasts, targets, cal, alpha)
    share = alpha / len(targets)
    out["bonferroni"] = {k: single_look_bound(forecasts[k], targets[k], cal, share)
                         for k in targets}
    out["replay_reused"] = out["replay"]
    return out


def split_metrics(
    net: Network, roles: tuple[np.ndarray, np.ndarray, np.ndarray], alpha: float
) -> dict[tuple[str, str], tuple[float, float]]:
    """(method, look) -> (coverage, mean bound) on set D; path methods use look ``all``."""
    fit, cal, new = roles
    bounds = bounds_for_split(net, fit, cal, alpha)
    out = {}
    for name in PER_LOOK:
        for k, u in bounds[name].items():
            out[name, f"{k.seen}/{k.labels}"] = (
                float((net.tables[k].target <= u)[new].mean()), float(u[new].mean()))
    for name in PATH:
        held = np.all([net.tables[k].target <= u for k, u in bounds[name].items()], axis=0)
        mean = np.mean([u[new].mean() for u in bounds[name].values()])
        out[name, "all"] = (float(held[new].mean()), float(mean))
        for k, u in bounds[name].items():
            if name != "replay_reused":
                out[name, f"{k.seen}/{k.labels}"] = (
                    float((net.tables[k].target <= u)[new].mean()), float(u[new].mean()))
    return out


def evaluate(net: Network, alpha: float, n_splits: int, seed: int) -> dict[str, dict]:
    """Mean over re-splits of coverage and mean bound."""
    runs = [split_metrics(net, split_roles(net.size, seed, i), alpha) for i in range(n_splits)]
    return {f"{m}|{k}": {"coverage": float(np.mean([r[m, k][0] for r in runs])),
                         "mean_bound": float(np.mean([r[m, k][1] for r in runs]))}
            for m, k in runs[0]}


def bootstrap(
    net: Network, alpha: float, n_boot: int, n_splits: int, seed: int, stream: int = 0
) -> dict[tuple[str, str], np.ndarray]:
    """Hospital bootstrap: replicates x (coverage, mean bound), copies sharing one role.

    Different ``stream`` values give independent replicates over the same re-splits.
    """
    rng = np.random.default_rng([seed, 77, stream] if stream else [seed, 77])
    roles = [split_roles(net.size, seed, i) for i in range(n_splits)]
    draws: dict[tuple[str, str], list] = {}
    for _ in range(n_boot):
        count = np.bincount(rng.integers(0, net.size, net.size), minlength=net.size)
        runs = [split_metrics(net, tuple(np.repeat(r, count[r]) for r in split), alpha)
                for split in roles]
        for key in runs[0]:
            draws.setdefault(key, []).append(np.mean([r[key] for r in runs], axis=0))
    return {key: np.array(v) for key, v in draws.items()}
