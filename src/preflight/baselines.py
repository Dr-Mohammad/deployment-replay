"""Label-free baselines and CPD forecasters for hospital-level certificates.

Every forecaster implements ``fit(Z, y)`` / ``predict(Z)`` so it can be passed
to the same split-conformal wrappers in :mod:`preflight.conformal`.

The eight baselines of Study 1 are: source error, random-effects
prediction interval, self-confidence, ATC, DoC, classifier AUC/MMD regression,
case-mix regression and seed disagreement. CPD methods add the structural
``g = D_h`` and a ridge on at most eight label-free features.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from preflight.conformal import (
    FeatureForecaster,
    RidgeCVForecaster,
    RidgeForecaster,
    SelfConfidenceForecaster,
    StructuralForecaster,
    _as_1d,
    _as_2d,
)

BASELINE_NAMES: tuple[str, ...] = (
    "source_error",
    "random_effects_interval",
    "self_confidence",
    "atc",
    "doc",
    "classifier_auc_or_mmd",
    "case_mix",
    "seed_disagreement",
)

CPD_METHODS: tuple[str, ...] = ("cpd_structural", "cpd_ridge")
NON_CPD_METHODS: tuple[str, ...] = BASELINE_NAMES + ("label_free_ridge",)


class ConstantForecaster:
    """Constant forecast, e.g. source error assuming no shift."""

    def __init__(self, value: float) -> None:
        self.value = float(value)
        self.n_features_in_: int | None = None

    def fit(self, Z: np.ndarray, y: np.ndarray) -> ConstantForecaster:
        Z_array = _as_2d(Z)
        _as_1d(y, Z_array.shape[0], "y")
        self.n_features_in_ = int(Z_array.shape[1])
        return self

    def predict(self, Z: np.ndarray) -> np.ndarray:
        Z_array = _as_2d(Z)
        if self.n_features_in_ is not None and Z_array.shape[1] != self.n_features_in_:
            raise ValueError("Z has a different number of features than during fit")
        return np.full(Z_array.shape[0], self.value, dtype=float)


class RandomEffectsForecaster:
    """Mean plus a between-hospital random-effects margin from internal validation."""

    def __init__(self, z_multiplier: float = 1.96) -> None:
        self.z_multiplier = float(z_multiplier)
        self.mean_: float = 0.0
        self.tau_: float = 0.0
        self.n_features_in_: int | None = None

    def fit(self, Z: np.ndarray, y: np.ndarray) -> RandomEffectsForecaster:
        Z_array = _as_2d(Z)
        y_array = _as_1d(y, Z_array.shape[0], "y")
        self.mean_ = float(np.mean(y_array))
        self.tau_ = float(np.std(y_array, ddof=1)) if y_array.size > 1 else 0.0
        self.n_features_in_ = int(Z_array.shape[1])
        return self

    def predict(self, Z: np.ndarray) -> np.ndarray:
        Z_array = _as_2d(Z)
        if self.n_features_in_ is not None and Z_array.shape[1] != self.n_features_in_:
            raise ValueError("Z has a different number of features than during fit")
        return np.full(Z_array.shape[0], self.mean_ + self.z_multiplier * self.tau_, dtype=float)


class TransformedColumnForecaster(FeatureForecaster):
    """Apply a monotone transform to one column (e.g. 1 - ATC)."""

    def __init__(self, feature_index: int, transform: Callable[[np.ndarray], np.ndarray]) -> None:
        super().__init__(feature_index=feature_index)
        self.transform = transform

    def predict(self, Z: np.ndarray) -> np.ndarray:
        return np.asarray(self.transform(super().predict(Z)), dtype=float)


def _indices_for(names: Sequence[str], feature_names: Sequence[str]) -> list[int]:
    lookup = {name: index for index, name in enumerate(feature_names)}
    return [lookup[name] for name in names if name in lookup]


def _make_ridge(
    feature_indices: Sequence[int],
    ridge_alpha: float = 1.0,
    ridge_alphas: Sequence[float] | None = None,
) -> RidgeForecaster | RidgeCVForecaster:
    if ridge_alphas is not None:
        return RidgeCVForecaster(
            feature_indices=feature_indices,
            max_features=8,
            ridge_alphas=ridge_alphas,
        )
    return RidgeForecaster(
        feature_indices=feature_indices,
        max_features=8,
        ridge_alpha=ridge_alpha,
    )


def build_forecasters(
    feature_names: Sequence[str],
    source_error: float,
    ridge_alpha: float = 1.0,
    ridge_alphas: Sequence[float] | None = None,
) -> dict[str, object]:
    """Construct all label-free baselines and CPD methods for a feature schema."""
    names = list(feature_names)
    forecasters: dict[str, object] = {
        "source_error": ConstantForecaster(source_error),
        "random_effects_interval": RandomEffectsForecaster(),
    }
    if "mean_p_variance" in names:
        forecasters["self_confidence"] = SelfConfidenceForecaster(
            variance_index=names.index("mean_p_variance")
        )
    if "atc" in names:
        forecasters["atc"] = TransformedColumnForecaster(
            feature_index=names.index("atc"),
            transform=lambda values: 1.0 - np.clip(values, 0.0, 1.0),
        )
    if "doc" in names:
        forecasters["doc"] = TransformedColumnForecaster(
            feature_index=names.index("doc"),
            transform=lambda values: 1.0 - np.clip(values, 0.0, 1.0),
        )
    auc_mmd = _indices_for(("domain_auc", "mmd"), names)
    if auc_mmd:
        forecasters["classifier_auc_or_mmd"] = _make_ridge(
            auc_mmd, ridge_alpha=ridge_alpha, ridge_alphas=ridge_alphas
        )
    case_mix = _indices_for(("case_mix_age", "case_mix_sex_male", "mean_p"), names)
    if case_mix:
        forecasters["case_mix"] = _make_ridge(
            case_mix, ridge_alpha=ridge_alpha, ridge_alphas=ridge_alphas
        )
    if "seed_disagreement" in names:
        forecasters["seed_disagreement"] = FeatureForecaster(
            feature_index=names.index("seed_disagreement")
        )

    if "cpd_rms" in names:
        forecasters["cpd_structural"] = StructuralForecaster(cpd_index=names.index("cpd_rms"))
    elif "ppd_rms" in names:
        forecasters["cpd_structural"] = StructuralForecaster(cpd_index=names.index("ppd_rms"))
    cpd_features = _indices_for(
        (
            "cpd_rms",
            "cpd_rank_disagreement",
            "cpd_jaccard_top10",
            "ppd_rms",
            "ppd_rank_disagreement",
            "ppd_jaccard_top10",
            "mean_p_variance",
            "mean_p",
            "patient_count",
            "case_mix_age",
            "case_mix_sex_male",
        ),
        names,
    )
    if cpd_features:
        forecasters["cpd_ridge"] = _make_ridge(
            cpd_features[:8], ridge_alpha=ridge_alpha, ridge_alphas=ridge_alphas
        )
    label_free_features = _indices_for(
        (
            "mean_p_variance",
            "mean_p",
            "patient_count",
            "case_mix_age",
            "case_mix_sex_male",
            "domain_auc",
            "mmd",
        ),
        names,
    )
    if label_free_features:
        forecasters["label_free_ridge"] = _make_ridge(
            label_free_features[:8], ridge_alpha=ridge_alpha, ridge_alphas=ridge_alphas
        )
    return forecasters
