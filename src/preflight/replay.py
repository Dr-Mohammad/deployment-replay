"""Deployment-replay certificates for a fixed model at a new hospital.

Every labelled hospital is replayed as if it were the new one. At a look ``(seen, labels)``
the first ``seen`` admissions are visible, the outcomes of the first ``labels`` of them are
known, and the target is the mean loss over the next ``horizon`` patients with a known
outcome. The new hospital goes through the same function, so its score is exchangeable with
the calibration scores whenever the hospitals are; patients within a hospital may be
dependent and hospital size may be related to the error.

For a binary outcome any loss is affine in the outcome::

    l(y, p) = [l(0, p) + p d(p)] + (y - p) d(p),   d(p) = l(1, p) - l(0, p)

The bracket is the loss the model expects of itself and needs no outcome. The certificate
forecasts the mean loss from it and scales the conformal score by
``sqrt(tau^2 + mean[p (1 - p) d(p)^2] / horizon)``, which needs no outcome either.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from preflight.conformal import conformal_quantile

RIDGE_ALPHAS = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0)
MIN_TAU2 = 1e-10
EPS = 1e-6


@dataclass(frozen=True)
class Loss:
    """A loss for a binary outcome, given by its values at ``y = 0`` and ``y = 1``."""

    name: str
    at_zero: Callable[[np.ndarray], np.ndarray]
    at_one: Callable[[np.ndarray], np.ndarray]

    def slope(self, p: np.ndarray) -> np.ndarray:
        return self.at_one(p) - self.at_zero(p)

    def value(self, y: np.ndarray, p: np.ndarray) -> np.ndarray:
        return self.at_zero(p) + np.asarray(y, dtype=float) * self.slope(p)

    def expected(self, p: np.ndarray) -> np.ndarray:
        """Expected loss if the outcome were drawn with probability ``p``."""
        return self.at_zero(p) + p * self.slope(p)

    def variance(self, p: np.ndarray) -> np.ndarray:
        """Variance of the loss if the outcome were drawn with probability ``p``."""
        return p * (1.0 - p) * self.slope(p) ** 2


def _clip(p: np.ndarray) -> np.ndarray:
    return np.clip(p, EPS, 1.0 - EPS)


def decision_loss(threshold: float) -> Loss:
    """Cost of acting when ``p >= threshold``: a false alarm costs ``threshold``, a missed
    event ``1 - threshold`` (the weights behind net benefit)."""
    if not 0.0 < threshold < 1.0:
        raise ValueError("threshold must be in (0, 1)")
    return Loss(
        f"decision_{threshold:g}",
        lambda p: threshold * (p >= threshold),
        lambda p: (1.0 - threshold) * (p < threshold),
    )


BRIER = Loss("brier", lambda p: p**2, lambda p: (1.0 - p) ** 2)
LOG = Loss("log", lambda p: -np.log1p(-_clip(p)), lambda p: -np.log(_clip(p)))


@dataclass(frozen=True)
class Look:
    """What a hospital knows at one check: admissions seen and outcomes known."""

    seen: int
    labels: int

    def __post_init__(self) -> None:
        if self.seen < 1 or not 0 <= self.labels <= self.seen:
            raise ValueError("a look needs seen >= 1 and 0 <= labels <= seen")


@dataclass(frozen=True)
class Replay:
    """One hospital at one look. ``target`` is NaN if fewer than ``horizon`` patients follow."""

    expected: float
    mean_p: float
    excess: float
    n_labels: int
    label_loss: float
    label_loss_var: float
    unit_variance: float
    target: float


def replay_hospital(p: np.ndarray, y: np.ndarray, loss: Loss, look: Look, horizon: int) -> Replay:
    """Replay one hospital's admissions, in order; ``y`` is NaN where the outcome is unknown."""
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=float)
    if p.shape != y.shape or p.ndim != 1:
        raise ValueError("p and y must be one-dimensional and of equal length")
    if horizon < 1:
        raise ValueError("horizon must be positive")
    if p.size < look.seen:
        raise ValueError("the hospital has fewer admissions than the look needs")
    seen = p[: look.seen]
    early = ~np.isnan(y[: look.labels])
    p_lab, y_lab = p[: look.labels][early], y[: look.labels][early]
    residual = (y_lab - p_lab) * loss.slope(p_lab)
    known = loss.value(y_lab, p_lab)
    later = np.flatnonzero(~np.isnan(y[look.seen :]))[:horizon] + look.seen
    target = float(loss.value(y[later], p[later]).mean()) if later.size == horizon else np.nan
    return Replay(
        expected=float(loss.expected(seen).mean()),
        mean_p=float(seen.mean()),
        excess=float(residual.mean()) if residual.size else 0.0,
        n_labels=int(residual.size),
        label_loss=float(known.mean()) if known.size else np.nan,
        label_loss_var=float(known.var(ddof=1)) if known.size > 1 else np.nan,
        unit_variance=float(loss.variance(seen).mean()),
        target=target,
    )


@dataclass(frozen=True)
class LookTable:
    """All hospitals at one look, one array entry per hospital."""

    look: Look
    horizon: int
    expected: np.ndarray
    mean_p: np.ndarray
    excess: np.ndarray
    n_labels: np.ndarray
    label_loss: np.ndarray
    label_loss_var: np.ndarray
    unit_variance: np.ndarray
    target: np.ndarray

    def features(self) -> np.ndarray:
        columns = [self.expected, self.mean_p]
        if self.look.labels:
            columns.append(self.excess)
        return np.column_stack(columns)


def replay_table(
    hospitals: Sequence[tuple[np.ndarray, np.ndarray]], loss: Loss, look: Look, horizon: int
) -> LookTable:
    rows = [replay_hospital(p, y, loss, look, horizon) for p, y in hospitals]
    names = ("expected", "mean_p", "excess", "n_labels", "label_loss", "label_loss_var",
             "unit_variance", "target")
    return LookTable(look, horizon, *(np.array([getattr(r, n) for r in rows]) for n in names))


@dataclass(frozen=True)
class LookForecast:
    """Forecast of the mean loss at one look and its label-free scale."""

    centre: np.ndarray
    scale: np.ndarray

    def score(self, target: np.ndarray) -> np.ndarray:
        return (target - self.centre) / self.scale


def forecast_look(table: LookTable, fit: np.ndarray) -> LookForecast:
    """Fit on the hospitals ``fit`` and forecast every hospital in ``table``.

    A ridge regression predicts the gap between the realised loss and the loss the model
    expects, so with strong shrinkage the forecast falls back on the expected loss plus a
    constant. ``tau^2`` is the residual variance on ``fit`` beyond the sampling variance.
    """
    x, gap = table.features(), table.target - table.expected
    if not np.isfinite(gap[fit]).all():
        raise ValueError("every fitting hospital needs a full horizon")
    model = make_pipeline(StandardScaler(), RidgeCV(alphas=RIDGE_ALPHAS))
    model.fit(x[fit], gap[fit])
    predicted = model.predict(x)
    noise = table.unit_variance / table.horizon
    dof = max(fit.size - x.shape[1] - 1, 1)
    squared = float(((gap[fit] - predicted[fit]) ** 2).sum()) / dof
    tau2 = max(squared - float(noise[fit].mean()), MIN_TAU2)
    return LookForecast(table.expected + predicted, np.sqrt(tau2 + noise))


def single_look_bound(
    forecast: LookForecast, target: np.ndarray, calibrate: np.ndarray, alpha: float
) -> np.ndarray:
    """Upper bound valid at one look fixed in advance."""
    q = conformal_quantile(forecast.score(target)[calibrate], alpha)
    return forecast.centre + q * forecast.scale


def path_bounds(
    forecasts: Mapping[Look, LookForecast],
    targets: Mapping[Look, np.ndarray],
    calibrate: np.ndarray,
    alpha: float,
) -> dict[Look, np.ndarray]:
    """Upper bounds that hold at all looks together with probability at least 1 - alpha."""
    if not forecasts or set(forecasts) != set(targets):
        raise ValueError("forecasts and targets must share the same non-empty looks")
    worst = np.max([forecasts[k].score(targets[k])[calibrate] for k in forecasts], axis=0)
    q = conformal_quantile(worst, alpha)
    return {k: f.centre + q * f.scale for k, f in forecasts.items()}
