"""Synthetic multi-hospital generator for code tests and conformal validation.

The generator is deliberately not a clinical dataset. Hospitals draw hospital
effects independently from a common distribution, so hospitals are exchangeable
by construction when split into forecaster, calibration and target roles.
Practice shift affects the full model F but not the outcome, creating a
label-free CPD signal that correlates with F's error.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import polars as pl
from scipy.special import expit

from preflight.disagreement import clinical_practice_disagreement
from preflight.metrics import hospital_error, patient_weighted_mean

FEATURE_NAMES: tuple[str, ...] = (
    "cpd_rms",
    "cpd_rank_disagreement",
    "cpd_jaccard_top10",
    "mean_p_variance",
    "mean_risk",
    "patient_count",
    "case_mix",
    "measurement_intensity",
)


@dataclass(frozen=True)
class SyntheticConfig:
    """Parameters for the synthetic hospital generator."""

    seed: int = 20261215
    n_hospitals: int = 40
    min_patients_per_hospital: int = 20
    max_patients_per_hospital: int = 40
    max_windows_per_patient: int = 3
    base_logit: float = -2.2
    severity_slope: float = 1.2
    practice_shift_sd: float = 0.55
    prevalence_shift_sd: float = 0.20
    physiology_noise_sd: float = 0.25
    practice_noise_sd: float = 0.35
    case_mix_sd: float = 0.30
    window_severity_sd: float = 0.35
    process_signal_slope: float = 0.25

    def __post_init__(self) -> None:
        if self.n_hospitals < 1:
            raise ValueError("n_hospitals must be positive")
        if self.min_patients_per_hospital < 1:
            raise ValueError("min_patients_per_hospital must be positive")
        if self.max_patients_per_hospital < self.min_patients_per_hospital:
            raise ValueError("max_patients_per_hospital must be >= min_patients_per_hospital")
        if self.max_windows_per_patient < 1:
            raise ValueError("max_windows_per_patient must be positive")
        if any(
            value < 0.0
            for value in (
                self.practice_shift_sd,
                self.prevalence_shift_sd,
                self.physiology_noise_sd,
                self.practice_noise_sd,
                self.case_mix_sd,
                self.window_severity_sd,
            )
        ):
            raise ValueError("standard deviations must be non-negative")

    @classmethod
    def from_config(cls, config: Mapping[str, Any]) -> SyntheticConfig:
        synthetic = dict(config["synthetic"])
        synthetic["seed"] = int(config["seed"])
        allowed = {field for field in cls.__dataclass_fields__}
        unknown = set(synthetic) - allowed
        if unknown:
            raise ValueError(f"Unknown synthetic config keys: {sorted(unknown)}")
        return cls(**synthetic)


@dataclass(frozen=True)
class SyntheticHospital:
    """One synthetic hospital with window-level predictions and labels."""

    hospital_id: str
    patient_ids: np.ndarray
    labels: np.ndarray
    p_clinical: np.ndarray
    p_full: np.ndarray
    features: dict[str, float]

    @property
    def n_patients(self) -> int:
        return int(np.unique(self.patient_ids).size)

    @property
    def n_windows(self) -> int:
        return int(self.labels.size)

    def error_full(self) -> float:
        return hospital_error(self.labels, self.p_full, self.patient_ids)

    def error_clinical(self) -> float:
        return hospital_error(self.labels, self.p_clinical, self.patient_ids)

    def feature_vector(self, names: Sequence[str] = FEATURE_NAMES) -> np.ndarray:
        return np.asarray([self.features[name] for name in names], dtype=float)

    def with_labels(self, labels: np.ndarray) -> SyntheticHospital:
        """Return a copy with replaced labels; features and predictions stay fixed."""
        new_labels = np.asarray(labels)
        if new_labels.shape != self.labels.shape:
            raise ValueError("Replacement labels must match the original shape")
        return replace(self, labels=new_labels.copy())


@dataclass(frozen=True)
class SyntheticCohort:
    """Collection of synthetic hospitals and helpers for matrix extraction."""

    hospitals: tuple[SyntheticHospital, ...]
    feature_names: tuple[str, ...] = FEATURE_NAMES

    def __len__(self) -> int:
        return len(self.hospitals)

    def hospital_ids(self) -> tuple[str, ...]:
        return tuple(hospital.hospital_id for hospital in self.hospitals)

    def by_id(self) -> dict[str, SyntheticHospital]:
        return {hospital.hospital_id: hospital for hospital in self.hospitals}

    def subset(self, hospital_ids: Sequence[str]) -> SyntheticCohort:
        lookup = self.by_id()
        missing = [h for h in hospital_ids if h not in lookup]
        if missing:
            raise KeyError(f"Unknown synthetic hospitals: {missing}")
        return SyntheticCohort(
            hospitals=tuple(lookup[h] for h in hospital_ids),
            feature_names=self.feature_names,
        )

    def feature_matrix(
        self, hospital_ids: Sequence[str] | None = None, names: Sequence[str] | None = None
    ) -> np.ndarray:
        selected = self.hospitals if hospital_ids is None else self.subset(hospital_ids).hospitals
        feature_names = self.feature_names if names is None else tuple(names)
        return np.vstack([hospital.feature_vector(feature_names) for hospital in selected])

    def errors_full(self, hospital_ids: Sequence[str] | None = None) -> np.ndarray:
        selected = self.hospitals if hospital_ids is None else self.subset(hospital_ids).hospitals
        return np.asarray([hospital.error_full() for hospital in selected], dtype=float)

    def errors_clinical(self, hospital_ids: Sequence[str] | None = None) -> np.ndarray:
        selected = self.hospitals if hospital_ids is None else self.subset(hospital_ids).hospitals
        return np.asarray([hospital.error_clinical() for hospital in selected], dtype=float)

    def patient_to_hospital(self) -> dict[int, str]:
        mapping: dict[int, str] = {}
        for hospital in self.hospitals:
            for patient_id in np.unique(hospital.patient_ids):
                mapping[int(patient_id)] = hospital.hospital_id
        return mapping


def generate_synthetic_hospital(
    hospital_index: int,
    rng: np.random.Generator,
    config: SyntheticConfig,
    next_patient_id: int,
) -> tuple[SyntheticHospital, int]:
    """Generate one hospital and return it with the next free patient id."""
    n_patients = int(
        rng.integers(config.min_patients_per_hospital, config.max_patients_per_hospital + 1)
    )
    windows_per_patient = rng.integers(1, config.max_windows_per_patient + 1, size=n_patients)
    local_patient = np.repeat(np.arange(n_patients), windows_per_patient)
    patient_ids = next_patient_id + local_patient
    next_id = next_patient_id + n_patients
    n_windows = int(patient_ids.size)

    case_mix_shift = float(rng.normal(0.0, config.case_mix_sd))
    patient_severity = rng.normal(case_mix_shift, 1.0, size=n_patients)
    window_severity = patient_severity[local_patient] + rng.normal(
        0.0, config.window_severity_sd, size=n_windows
    )
    prevalence_shift = float(rng.normal(0.0, config.prevalence_shift_sd))
    practice_shift = float(rng.normal(0.0, config.practice_shift_sd))
    process_signal = rng.normal(0.0, 1.0, size=n_windows)

    outcome_logit = config.base_logit + config.severity_slope * window_severity + prevalence_shift
    outcome_probability = expit(outcome_logit)
    labels = rng.binomial(1, outcome_probability).astype(int)

    logit_clinical = (
        config.base_logit
        + config.severity_slope * window_severity
        + rng.normal(0.0, config.physiology_noise_sd, size=n_windows)
    )
    logit_full = (
        config.base_logit
        + config.severity_slope * window_severity
        + practice_shift
        + config.process_signal_slope * process_signal
        + rng.normal(0.0, config.practice_noise_sd, size=n_windows)
    )
    p_clinical = expit(logit_clinical)
    p_full = expit(logit_full)

    cpd = clinical_practice_disagreement(
        p_full, p_clinical, patient_ids=patient_ids, alert_fraction=0.10
    )
    mean_p_variance = patient_weighted_mean(p_full * (1.0 - p_full), patient_ids)
    mean_risk = patient_weighted_mean(p_full, patient_ids)
    features = {
        "cpd_rms": cpd.rms,
        "cpd_rank_disagreement": cpd.rank_disagreement,
        "cpd_jaccard_top10": cpd.jaccard_top10,
        "mean_p_variance": mean_p_variance,
        "mean_risk": mean_risk,
        "patient_count": float(n_patients),
        "case_mix": float(np.mean(patient_severity)),
        "measurement_intensity": float(n_windows / n_patients),
    }
    hospital = SyntheticHospital(
        hospital_id=f"H{hospital_index:04d}",
        patient_ids=patient_ids,
        labels=labels,
        p_clinical=p_clinical,
        p_full=p_full,
        features=features,
    )
    return hospital, next_id


def generate_synthetic_cohort(config: SyntheticConfig | None = None) -> SyntheticCohort:
    """Generate a cohort of exchangeable synthetic hospitals."""
    cfg = config or SyntheticConfig()
    rng = np.random.default_rng(cfg.seed)
    hospitals: list[SyntheticHospital] = []
    next_patient_id = 0
    for hospital_index in range(cfg.n_hospitals):
        hospital, next_patient_id = generate_synthetic_hospital(
            hospital_index, rng, cfg, next_patient_id
        )
        hospitals.append(hospital)
    return SyntheticCohort(hospitals=tuple(hospitals))


def generate_synthetic_summaries(
    n_hospitals: int = 30, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Fast hospital-level exchangeable summaries for Monte Carlo coverage tests.

    Returns ``(Z, errors)`` where ``Z`` has columns
    ``(cpd_rms, mean_p_variance, patient_count, case_mix)`` and ``errors`` is the
    target ``e_h = sqrt(Brier_h)``. Hospital effects are drawn independently
    from one common distribution, so hospitals are exchangeable. This is a
    hospital-level companion to :func:`generate_synthetic_cohort`, intended for
    the 1,000-run conformal coverage test; it is not clinical data.
    """
    if n_hospitals < 1:
        raise ValueError("n_hospitals must be positive")
    rng = np.random.default_rng(seed)
    n = int(n_hospitals)
    case_mix = rng.normal(0.0, 0.30, size=n)
    practice_shift = rng.normal(0.0, 0.55, size=n)
    prevalence_shift = rng.normal(0.0, 0.20, size=n)
    patient_count = rng.integers(10, 15, size=n).astype(float)
    cpd_rms = 0.05 + 0.04 * np.abs(practice_shift) + rng.normal(0.0, 0.006, size=n)
    cpd_rms = np.clip(cpd_rms, 0.01, None)
    mean_p_variance = np.clip(rng.normal(0.09, 0.015, size=n) + 0.01 * case_mix, 0.01, 0.24)
    errors = (
        0.20
        + 0.10 * np.abs(practice_shift)
        + 0.08 * np.abs(prevalence_shift)
        + rng.normal(0.0, 0.025, size=n)
        + 0.005 * np.sqrt(20.0 / patient_count)
    )
    errors = np.clip(errors, 0.02, 0.95)
    features = np.column_stack([cpd_rms, mean_p_variance, patient_count, case_mix])
    return features, errors


def generate_synthetic_analysis_table(n_hospitals: int = 120, seed: int = 20261215) -> pl.DataFrame:
    """Hospital-level synthetic table for exercising evaluation, H1-H3 and reporting.

    All hospital effects are drawn independently from common distributions.
    This is synthetic code-validation data, never clinical evidence.
    """
    if n_hospitals < 20:
        raise ValueError("n_hospitals must be at least 20")
    rng = np.random.default_rng(int(seed))
    n = int(n_hospitals)
    case_mix = rng.normal(0.0, 0.35, size=n)
    practice_shift = rng.normal(0.0, 0.65, size=n)
    prevalence_shift = rng.normal(0.0, 0.25, size=n)
    patient_count = rng.integers(40, 260, size=n)
    n_windows = patient_count * rng.integers(2, 5, size=n)

    cpd_rms = np.clip(
        0.045 + 0.050 * np.abs(practice_shift) + rng.normal(0.0, 0.006, size=n),
        0.01,
        None,
    )
    cpd_rank_disagreement = np.clip(
        0.12 + 0.22 * np.abs(practice_shift) + rng.normal(0.0, 0.03, size=n), 0.0, 1.0
    )
    cpd_jaccard_top10 = np.clip(
        0.80 - 0.25 * np.abs(practice_shift) + rng.normal(0.0, 0.03, size=n), 0.0, 1.0
    )
    mean_p = expit(-1.7 + 0.20 * case_mix + 0.12 * practice_shift + rng.normal(0.0, 0.08, size=n))
    mean_p_variance = np.clip(mean_p * (1.0 - mean_p) + rng.normal(0.0, 0.005, size=n), 0.01, 0.24)
    sd_p = np.clip(np.sqrt(mean_p_variance) * 1.15 + rng.normal(0.0, 0.005, size=n), 0.01, 0.25)
    q10_p = np.clip(mean_p - 1.2816 * sd_p, 0.0, 1.0)
    q50_p = np.clip(mean_p, 0.0, 1.0)
    q90_p = np.clip(mean_p + 1.2816 * sd_p, 0.0, 1.0)
    atc = np.clip(
        0.80
        - 0.055 * np.abs(practice_shift)
        - 0.035 * np.abs(prevalence_shift)
        + rng.normal(0.0, 0.015, size=n),
        0.15,
        0.99,
    )
    doc = np.clip(
        0.56
        - 0.10 * np.abs(practice_shift)
        - 0.04 * np.abs(prevalence_shift)
        + rng.normal(0.0, 0.015, size=n),
        0.05,
        0.99,
    )
    seed_disagreement = np.clip(
        0.035 + 0.030 * np.abs(practice_shift) + rng.normal(0.0, 0.005, size=n), 0.005, None
    )
    domain_auc = np.clip(
        0.54
        + 0.15 * np.abs(practice_shift)
        + 0.05 * np.abs(prevalence_shift)
        + rng.normal(0.0, 0.02, size=n),
        0.5,
        0.99,
    )
    mmd = np.clip(
        0.015 + 0.040 * np.abs(practice_shift) + rng.normal(0.0, 0.006, size=n), 0.0, None
    )
    case_mix_age = np.clip(60.0 + 14.0 * case_mix + rng.normal(0.0, 4.0, size=n), 18.0, 95.0)
    case_mix_sex_male = np.clip(0.50 + 0.08 * case_mix + rng.normal(0.0, 0.04, size=n), 0.0, 1.0)

    brier_F = np.clip(
        0.030
        + 0.040 * np.abs(practice_shift)
        + 0.022 * np.abs(prevalence_shift)
        + 0.012 * np.abs(case_mix)
        + rng.normal(0.0, 0.007, size=n),
        0.005,
        0.24,
    )
    brier_C = np.clip(
        0.028
        + 0.020 * np.abs(prevalence_shift)
        + 0.014 * np.abs(case_mix)
        + rng.normal(0.0, 0.007, size=n),
        0.005,
        0.24,
    )
    e_F = np.sqrt(brier_F)
    e_C = np.sqrt(brier_C)
    oe_F = np.clip(
        1.0
        + 0.12 * practice_shift
        + 0.10 * prevalence_shift
        + rng.normal(0.0, 0.05, size=n),
        0.4,
        1.8,
    )
    source_auroc = 0.86
    auroc_F = np.clip(
        source_auroc
        - 0.55 * (e_F - np.median(e_F))
        - 0.20 * np.abs(prevalence_shift)
        + rng.normal(0.0, 0.018, size=n),
        0.55,
        0.99,
    )
    auroc_C = np.clip(
        source_auroc
        - 0.45 * (e_C - np.median(e_C))
        - 0.10 * np.abs(prevalence_shift)
        + rng.normal(0.0, 0.018, size=n),
        0.55,
        0.99,
    )
    return pl.DataFrame(
        {
            "hospitalid": [f"H{i:04d}" for i in range(n)],
            "patient_count": patient_count.astype(int),
            "n_windows": n_windows.astype(int),
            "case_mix_age": case_mix_age,
            "case_mix_sex_male": case_mix_sex_male,
            "case_mix_comorbidity_burden": np.clip(
                0.35 + 0.12 * case_mix + rng.normal(0.0, 0.04, size=n), 0.0, 1.0
            ),
            "doc_completeness_clinical": np.clip(
                0.85 - 0.10 * np.abs(practice_shift) + rng.normal(0.0, 0.03, size=n), 0.1, 1.0
            ),
            "doc_completeness_practice": np.clip(
                0.70 - 0.15 * np.abs(practice_shift) + rng.normal(0.0, 0.04, size=n), 0.05, 1.0
            ),
            "unknown_share": np.clip(
                0.10 + 0.06 * np.abs(practice_shift) + rng.normal(0.0, 0.02, size=n), 0.0, 0.9
            ),
            "early_imaging_rate": np.clip(
                0.55 - 0.15 * practice_shift + rng.normal(0.0, 0.04, size=n), 0.0, 1.0
            ),
            "early_sample_rate": np.clip(
                0.60 - 0.12 * practice_shift + rng.normal(0.0, 0.04, size=n), 0.0, 1.0
            ),
            "onset_to_admission_q10": np.clip(
                1.0 + 0.5 * practice_shift + rng.normal(0.0, 0.2, size=n), 0.0, 20.0
            ),
            "onset_to_admission_q50": np.clip(
                3.0 + 1.0 * practice_shift + rng.normal(0.0, 0.4, size=n), 0.0, 20.0
            ),
            "onset_to_admission_q90": np.clip(
                6.0 + 1.5 * practice_shift + rng.normal(0.0, 0.6, size=n), 0.0, 30.0
            ),
            "mean_p": mean_p,
            "sd_p": sd_p,
            "q10_p": q10_p,
            "q50_p": q50_p,
            "q90_p": q90_p,
            "mean_p_variance": mean_p_variance,
            "atc": atc,
            "doc": doc,
            "cpd_rms": cpd_rms,
            "cpd_rank_disagreement": cpd_rank_disagreement,
            "cpd_jaccard_top10": cpd_jaccard_top10,
            "seed_disagreement": seed_disagreement,
            "domain_auc": domain_auc,
            "mmd": mmd,
            "brier_F": brier_F,
            "brier_C": brier_C,
            "e_F": e_F,
            "e_C": e_C,
            "auroc_F": auroc_F,
            "auroc_C": auroc_C,
            "oe_F": oe_F,
            "source_auroc": source_auroc,
            "practice_shift": practice_shift,
            "shift_strength": np.abs(practice_shift),
            "prevalence_shift": prevalence_shift,
        }
    )


SYNTHETIC_C_FEATURES: tuple[str, ...] = (
    "age",
    "sex_male",
    "hr_last",
    "hr_mean",
    "hr_slope",
    "sbp_last",
    "sbp_mean",
    "sbp_slope",
    "spo2_last",
    "spo2_mean",
    "spo2_slope",
)
SYNTHETIC_V_FEATURES: tuple[str, ...] = (
    *SYNTHETIC_C_FEATURES,
    "creatinine_last",
    "creatinine_mean",
    "creatinine_slope",
)
SYNTHETIC_F_PRACTICE_FEATURES: tuple[str, ...] = (
    "hr_count",
    "hr_median_interval",
    "hr_time_since_last",
    "hr_missing",
    "treatment_count",
    "infusion_count",
)
SYNTHETIC_F_FEATURES: tuple[str, ...] = (*SYNTHETIC_V_FEATURES, *SYNTHETIC_F_PRACTICE_FEATURES)


def generate_synthetic_window_table(
    n_hospitals: int = 40,
    seed: int = 20261215,
    min_patients_per_hospital: int = 18,
    max_patients_per_hospital: int = 28,
    windows_per_patient: int = 2,
    hospital_prefix: str = "H",
) -> pl.DataFrame:
    """Window-level synthetic table with C/V/F features and T1 labels.

    Practice intensity shifts F features but not physiology; this gives the
    full model a source-specific shortcut that degrades under practice shift.
    Synthetic code-validation data only.
    """
    if n_hospitals < 5:
        raise ValueError("n_hospitals must be at least 5")
    rng = np.random.default_rng(int(seed))
    frames: list[pl.DataFrame] = []
    next_patient = 0
    for hospital_index in range(n_hospitals):
        n_patients = int(rng.integers(min_patients_per_hospital, max_patients_per_hospital + 1))
        patient_ids = np.arange(next_patient, next_patient + n_patients)
        next_patient += n_patients
        case_mix_shift = float(rng.normal(0.0, 0.30))
        practice_shift = float(rng.normal(0.0, 0.75))
        prevalence_shift = float(rng.normal(0.0, 0.20))
        eta_patient = rng.normal(case_mix_shift, 1.0, size=n_patients)
        age_patient = np.clip(
            60.0 + 14.0 * case_mix_shift + rng.normal(0.0, 12.0, size=n_patients), 18.0, 95.0
        )
        sex_patient = rng.binomial(1, 0.5, size=n_patients).astype(float)

        patient_index = np.repeat(np.arange(n_patients), windows_per_patient)
        window_patient_ids = patient_ids[patient_index]
        prediction_hour = np.tile(np.arange(1, windows_per_patient + 1) * 6, n_patients).astype(int)
        n_windows = window_patient_ids.size
        eta_window = eta_patient[patient_index] + rng.normal(0.0, 0.30, size=n_windows)
        process_noise = 0.7 * eta_window + rng.normal(0.0, 1.0, size=n_windows)
        outcome_logit = -2.4 + 1.35 * eta_window + 0.25 * process_noise + prevalence_shift
        y = rng.binomial(1, expit(outcome_logit)).astype(int)

        hr_last = 80.0 + 9.0 * eta_window + rng.normal(0.0, 5.0, size=n_windows)
        hr_mean = 79.0 + 8.0 * eta_window + rng.normal(0.0, 4.0, size=n_windows)
        hr_slope = 0.4 * eta_window + rng.normal(0.0, 0.2, size=n_windows)
        sbp_last = 120.0 - 8.0 * eta_window + rng.normal(0.0, 8.0, size=n_windows)
        sbp_mean = 121.0 - 7.0 * eta_window + rng.normal(0.0, 6.0, size=n_windows)
        sbp_slope = -0.3 * eta_window + rng.normal(0.0, 0.2, size=n_windows)
        spo2_last = 96.0 - 2.2 * eta_window + rng.normal(0.0, 1.5, size=n_windows)
        spo2_mean = 96.5 - 2.0 * eta_window + rng.normal(0.0, 1.2, size=n_windows)
        spo2_slope = -0.2 * eta_window + rng.normal(0.0, 0.1, size=n_windows)
        creatinine_last = 85.0 + 18.0 * eta_window + rng.normal(0.0, 8.0, size=n_windows)
        creatinine_mean = 84.0 + 17.0 * eta_window + rng.normal(0.0, 7.0, size=n_windows)
        creatinine_slope = 0.5 * eta_window + rng.normal(0.0, 0.3, size=n_windows)

        hr_count = np.clip(
            np.round(
                np.exp(
                    1.6
                    + 0.55 * practice_shift
                    + 0.35 * process_noise
                    + rng.normal(0.0, 0.15, size=n_windows)
                )
            ),
            1.0,
            None,
        )
        hr_median_interval = np.clip(
            1.0 + 0.25 * practice_shift + rng.normal(0.0, 0.1, size=n_windows), 0.25, 6.0
        )
        hr_time_since_last = np.clip(
            0.5 - 0.15 * practice_shift + rng.normal(0.0, 0.2, size=n_windows), 0.0, 6.0
        )
        hr_missing = (rng.random(n_windows) < 0.05).astype(float)
        treatment_count = rng.poisson(
            np.exp(0.3 + 0.5 * practice_shift + 0.25 * process_noise)
        ).astype(float)
        infusion_count = rng.poisson(
            np.exp(0.1 + 0.45 * practice_shift + 0.20 * process_noise)
        ).astype(float)

        frames.append(
            pl.DataFrame(
                {
                    "hospitalid": [f"{hospital_prefix}{hospital_index:04d}"] * n_windows,
                    "patientunitstayid": window_patient_ids.astype(int),
                    "prediction_hour": prediction_hour,
                    "age": age_patient[patient_index],
                    "sex_male": sex_patient[patient_index],
                    "hr_last": hr_last,
                    "hr_mean": hr_mean,
                    "hr_slope": hr_slope,
                    "sbp_last": sbp_last,
                    "sbp_mean": sbp_mean,
                    "sbp_slope": sbp_slope,
                    "spo2_last": spo2_last,
                    "spo2_mean": spo2_mean,
                    "spo2_slope": spo2_slope,
                    "creatinine_last": creatinine_last,
                    "creatinine_mean": creatinine_mean,
                    "creatinine_slope": creatinine_slope,
                    "hr_count": hr_count,
                    "hr_median_interval": hr_median_interval,
                    "hr_time_since_last": hr_time_since_last,
                    "hr_missing": hr_missing,
                    "treatment_count": treatment_count,
                    "infusion_count": infusion_count,
                    "y_t1": y,
                }
            )
        )
    return pl.concat(frames, how="vertical").sort(
        ["hospitalid", "patientunitstayid", "prediction_hour"]
    )
