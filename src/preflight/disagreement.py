"""Clinical-Practice Disagreement (CPD): label-free hospital signals.

CPD compares the full model ``f_F`` with the clinical-state-only model
``f_C``. It needs no outcome labels:

* ``D_h = sqrt(mean_h[(f_F - f_C)^2])`` (patient-weighted when patient ids are
  supplied), matching the primary target definition;
* ``1 - Spearman(f_F, f_C)``;
* Jaccard overlap of the two top-10% alert sets.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.stats import spearmanr

from preflight.metrics import patient_weighted_mean


@dataclass(frozen=True)
class CPD:
    """Three label-free clinical-practice disagreement summaries at one hospital."""

    rms: float
    rank_disagreement: float
    jaccard_top10: float

    def as_dict(self) -> dict[str, float]:
        return {
            "cpd_rms": self.rms,
            "cpd_rank_disagreement": self.rank_disagreement,
            "cpd_jaccard_top10": self.jaccard_top10,
        }


def _rank_disagreement(p_full: np.ndarray, p_clinical: np.ndarray) -> float:
    """``1 - Spearman(f_F, f_C)`` with deterministic handling of constant vectors."""
    if p_full.size < 2:
        return 0.0
    full_constant = bool(np.all(p_full == p_full[0]))
    clinical_constant = bool(np.all(p_clinical == p_clinical[0]))
    if full_constant or clinical_constant:
        return 0.0 if np.allclose(p_full, p_clinical) else 1.0
    statistic = spearmanr(p_full, p_clinical).statistic
    if not np.isfinite(statistic):
        return 1.0
    return float(1.0 - statistic)


def _top_k_indices(scores: np.ndarray, alert_fraction: float) -> np.ndarray:
    k = max(1, min(scores.size, int(math.ceil(alert_fraction * scores.size))))
    return np.argsort(-scores, kind="stable")[:k]


def clinical_practice_disagreement(
    p_full: np.ndarray,
    p_clinical: np.ndarray,
    patient_ids: np.ndarray | None = None,
    alert_fraction: float = 0.10,
) -> CPD:
    """Compute CPD between the full model F and the clinical-state model C.

    ``rms = sqrt(mean_h[(f_F - f_C)^2])``. When ``patient_ids`` is supplied the
    mean is patient-weighted, matching the target error definition.
    """
    full = np.asarray(p_full, dtype=float)
    clinical = np.asarray(p_clinical, dtype=float)
    if full.ndim != 1 or clinical.ndim != 1 or full.shape != clinical.shape:
        raise ValueError("p_full and p_clinical must be 1D arrays of the same length")
    if full.size == 0:
        raise ValueError("CPD requires at least one prediction")
    if not 0.0 < alert_fraction <= 1.0:
        raise ValueError("alert_fraction must be in (0, 1]")
    if patient_ids is not None:
        ids = np.asarray(patient_ids)
        if ids.shape != full.shape:
            raise ValueError("patient_ids must have the same shape as predictions")
        squared = patient_weighted_mean((full - clinical) ** 2, ids)
    else:
        squared = float(np.mean((full - clinical) ** 2))
    rms = float(np.sqrt(max(squared, 0.0)))

    top_full = _top_k_indices(full, alert_fraction)
    top_clinical = _top_k_indices(clinical, alert_fraction)
    intersection = int(np.intersect1d(top_full, top_clinical, assume_unique=True).size)
    union = int(top_full.size + top_clinical.size - intersection)
    jaccard = float(intersection / union) if union > 0 else 1.0
    return CPD(
        rms=rms,
        rank_disagreement=_rank_disagreement(full, clinical),
        jaccard_top10=jaccard,
    )


