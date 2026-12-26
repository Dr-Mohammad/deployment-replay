"""Label-free hospital-level features Z_h for certificates and baselines.

Z_h never uses target-hospital outcome labels. It aggregates case mix,
documentation completeness, unknown shares, early-imaging/sample rates,
onset-to-admission delay quantiles, predicted-risk summaries, ATC, DoC,
source-vs-target classifier AUC, MMD, the three CPD forms, seed disagreement
and patient count. T2 adds measurement rates and median intervals per variable.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import polars as pl
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from preflight.adapters import (
    SIVEP_CLINICAL_FIELDS,
    SIVEP_COMORBIDITY_FIELDS,
)
from preflight.disagreement import clinical_practice_disagreement
from preflight.features import sivep_delay_value
from preflight.metrics import patient_weighted_mean

HOSPITAL_FEATURE_COLUMNS: tuple[str, ...] = (
    "patient_count",
    "n_windows",
    "case_mix_age",
    "case_mix_sex_male",
    "case_mix_comorbidity_burden",
    "doc_completeness_clinical",
    "doc_completeness_practice",
    "unknown_share",
    "early_imaging_rate",
    "early_sample_rate",
    "onset_to_admission_q10",
    "onset_to_admission_q50",
    "onset_to_admission_q90",
    "mean_p",
    "sd_p",
    "q10_p",
    "q50_p",
    "q90_p",
    "mean_p_variance",
    "atc",
    "doc",
    "cpd_rms",
    "cpd_rank_disagreement",
    "cpd_jaccard_top10",
    "seed_disagreement",
    "domain_auc",
    "mmd",
)


def _safe_mean(series: pl.Series) -> float:
    values = series.cast(pl.Float64, strict=False).fill_null(float("nan")).to_numpy().astype(float)
    values = values[np.isfinite(values)]
    return float(np.mean(values)) if values.size else float("nan")


def _mmd_rbf(source: np.ndarray, target: np.ndarray, max_rows: int = 400) -> float:
    source_array = np.asarray(source, dtype=float)
    target_array = np.asarray(target, dtype=float)
    if source_array.ndim != 2 or target_array.ndim != 2:
        return float("nan")
    if source_array.shape[0] == 0 or target_array.shape[0] == 0:
        return float("nan")
    if source_array.shape[0] > max_rows:
        source_array = source_array[:max_rows]
    if target_array.shape[0] > max_rows:
        target_array = target_array[:max_rows]
    pooled = np.vstack([source_array, target_array])
    pooled = pooled[np.all(np.isfinite(pooled), axis=1)]
    if pooled.shape[0] < 4:
        return 0.0
    source_clean = source_array[np.all(np.isfinite(source_array), axis=1)]
    target_clean = target_array[np.all(np.isfinite(target_array), axis=1)]
    if source_clean.shape[0] == 0 or target_clean.shape[0] == 0:
        return 0.0
    distances = np.sqrt(
        np.maximum(((pooled[:, None, :] - pooled[None, :, :]) ** 2).sum(axis=2), 0.0)
    )
    positive = distances[distances > 0]
    if positive.size == 0:
        return 0.0
    bandwidth = float(np.median(positive))
    if not np.isfinite(bandwidth) or bandwidth <= 0:
        bandwidth = 1.0
    gamma = 1.0 / (2.0 * bandwidth**2)

    def kernel(a: np.ndarray, b: np.ndarray) -> float:
        sq = ((a[:, None, :] - b[None, :, :]) ** 2).sum(axis=2)
        return float(np.mean(np.exp(-gamma * sq)))

    k_ss = kernel(source_clean, source_clean)
    k_tt = kernel(target_clean, target_clean)
    k_st = kernel(source_clean, target_clean)
    return float(max(k_ss + k_tt - 2.0 * k_st, 0.0))


def _domain_auc(source_features: np.ndarray, target_features: np.ndarray) -> float:
    source_array = np.asarray(source_features, dtype=float)
    target_array = np.asarray(target_features, dtype=float)
    if source_array.ndim != 2 or target_array.ndim != 2:
        return float("nan")
    if source_array.shape[0] == 0 or target_array.shape[0] == 0:
        return float("nan")
    X = np.vstack([source_array, target_array])
    y = np.concatenate(
        [np.zeros(source_array.shape[0], dtype=int), np.ones(target_array.shape[0], dtype=int)]
    )
    finite_rows = np.all(np.isfinite(X), axis=1)
    if np.unique(y[finite_rows]).size < 2 or finite_rows.sum() < 4:
        return 0.5
    X = X[finite_rows]
    y = y[finite_rows]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    classifier = LogisticRegression(C=0.1, max_iter=1000, solver="lbfgs")
    classifier.fit(X_scaled, y)
    probabilities = classifier.predict_proba(X_scaled)[:, 1]
    return float(roc_auc_score(y, probabilities))


def _source_atc_threshold(source: pl.DataFrame, p_col: str, y_col: str) -> tuple[float, float]:
    y = source[y_col].cast(pl.Int64, strict=False).fill_null(-1).to_numpy()
    p = source[p_col].cast(pl.Float64, strict=False).fill_null(float("nan")).to_numpy()
    mask = np.isfinite(p) & np.isin(y, [0, 1])
    if not np.any(mask):
        return 0.5, float("nan")
    p = p[mask]
    y = y[mask].astype(int)
    source_accuracy = float(np.mean((p >= 0.5).astype(int) == y))
    confidence = np.maximum(p, 1.0 - p)
    if source_accuracy <= 0.0:
        threshold = float(np.max(confidence) + 1e-12)
    elif source_accuracy >= 1.0:
        threshold = float(np.min(confidence))
    else:
        threshold = float(np.quantile(confidence, 1.0 - source_accuracy))
    return threshold, source_accuracy


def _aggregate_prediction_features(
    group: pl.DataFrame,
    patient_id_col: str,
    p_col: str,
    p_clinical_col: str,
    p_seed_col: str | None,
    atc_threshold: float | None,
    source_matrix: np.ndarray | None,
    domain_columns: list[str],
    source_frame: pl.DataFrame | None,
) -> dict[str, float]:
    p_full = group[p_col].cast(pl.Float64, strict=False).fill_null(float("nan")).to_numpy()
    p_clinical = (
        group[p_clinical_col].cast(pl.Float64, strict=False).fill_null(float("nan")).to_numpy()
    )
    finite = np.isfinite(p_full) & np.isfinite(p_clinical)
    p_full = np.clip(p_full[finite], 0.0, 1.0)
    p_clinical = np.clip(p_clinical[finite], 0.0, 1.0)
    patient_ids = group[patient_id_col].to_numpy()[finite]
    if p_full.size == 0:
        return {}
    cpd = clinical_practice_disagreement(p_full, p_clinical, patient_ids=patient_ids)
    mean_p = patient_weighted_mean(p_full, patient_ids)
    mean_p_variance = patient_weighted_mean(p_full * (1.0 - p_full), patient_ids)
    confidence = np.maximum(p_full, 1.0 - p_full)
    atc = float(np.mean(confidence >= atc_threshold)) if atc_threshold is not None else float("nan")
    doc = float(np.mean(np.abs(2.0 * p_full - 1.0)))
    if p_seed_col is not None and p_seed_col in group.columns:
        p_seed = (
            group[p_seed_col].cast(pl.Float64, strict=False).fill_null(float("nan")).to_numpy()[
                finite
            ]
        )
        seed_disagreement = float(
            np.sqrt(max(patient_weighted_mean((p_full - p_seed) ** 2, patient_ids), 0.0))
        )
    else:
        seed_disagreement = 0.0
    domain_auc = float("nan")
    mmd = float("nan")
    if source_matrix is not None and source_frame is not None and domain_columns:
        target_matrix = (
            group.select(
                [
                    pl.col(c).cast(pl.Float64, strict=False).fill_null(float("nan"))
                    for c in domain_columns
                ]
            )
            .to_numpy()
            .astype(float)
        )
        if source_matrix.shape[0] > 0 and target_matrix.shape[0] > 0:
            domain_auc = _domain_auc(source_matrix, target_matrix)
            mmd = _mmd_rbf(source_matrix, target_matrix)
    return {
        "patient_count": int(np.unique(patient_ids).size),
        "n_windows": int(p_full.size),
        "mean_p": mean_p,
        "sd_p": float(np.std(p_full)),
        "q10_p": float(np.quantile(p_full, 0.10)),
        "q50_p": float(np.quantile(p_full, 0.50)),
        "q90_p": float(np.quantile(p_full, 0.90)),
        "mean_p_variance": mean_p_variance,
        "atc": atc,
        "doc": doc,
        "cpd_rms": cpd.rms,
        "cpd_rank_disagreement": cpd.rank_disagreement,
        "cpd_jaccard_top10": cpd.jaccard_top10,
        "seed_disagreement": seed_disagreement,
        "domain_auc": domain_auc,
        "mmd": mmd,
    }


def build_sivep_hospital_features(
    records: pl.DataFrame,
    predictions: pl.DataFrame,
    source_predictions: pl.DataFrame | None = None,
    source_labels: pl.DataFrame | None = None,
    p_col: str = "p_F",
    p_clinical_col: str = "p_C",
    p_seed_col: str | None = None,
    y_col: str = "y_t1",
) -> pl.DataFrame:
    """Hospital-level Z_h for SIVEP T1 from record-level C/F predictions.

    ``predictions`` carries record_id, hospitalid and predicted risks. Target
    outcomes are never read; ``source_predictions``/``source_labels`` are used
    only to set the ATC threshold and domain-classifier reference.
    """
    required = {"record_id", "hospitalid", p_col, p_clinical_col}
    missing = sorted(required - set(predictions.columns))
    if missing:
        raise ValueError(f"predictions missing columns: {missing}")
    merged = predictions.join(
        records.select(
            "record_id",
            "hospital_id",
            "sample_date",
            "xray_date",
            "tomo_date",
            "onset_date",
            "admission_date",
            *dict.fromkeys(SIVEP_CLINICAL_FIELDS),
        ),
        on="record_id",
        how="left",
    )
    source_for_atc = source_predictions
    if (
        source_for_atc is not None
        and source_labels is not None
        and y_col not in source_for_atc.columns
    ):
        source_for_atc = source_for_atc.join(
            source_labels.select("record_id", y_col), on="record_id", how="inner"
        )
    atc_threshold: float | None = None
    if (
        source_for_atc is not None
        and y_col in source_for_atc.columns
        and p_col in source_for_atc.columns
    ):
        atc_threshold, _ = _source_atc_threshold(source_for_atc, p_col, y_col)
    domain_columns = [
        c
        for c in (p_col, p_clinical_col, "age_years", "sex_male")
        if c in merged.columns
    ]
    source_matrix: np.ndarray | None = None
    source_frame: pl.DataFrame | None = None
    if source_predictions is not None:
        source_frame = source_predictions
        source_columns = [c for c in domain_columns if c in source_predictions.columns]
        if source_columns:
            source_matrix = (
                source_predictions.select(
                    [
                        pl.col(c).cast(pl.Float64, strict=False).fill_null(float("nan"))
                        for c in source_columns
                    ]
                )
                .to_numpy()
                .astype(float)
            )
            domain_columns = source_columns
    rows: list[dict[str, float | str | int]] = []
    for key, group in merged.group_by("hospitalid", maintain_order=True):
        hospital_id = str(key[0])
        base = _aggregate_prediction_features(
            group=group,
            patient_id_col="record_id",
            p_col=p_col,
            p_clinical_col=p_clinical_col,
            p_seed_col=p_seed_col,
            atc_threshold=atc_threshold,
            source_matrix=source_matrix,
            domain_columns=domain_columns,
            source_frame=source_frame,
        )
        if not base:
            continue
        clinical_missing = np.mean(
            [
                np.mean(
                    group[c].cast(pl.Float64, strict=False).is_null().to_numpy().astype(float)
                )
                for c in SIVEP_CLINICAL_FIELDS
                if c in group.columns
            ]
        )
        comorbidity_burden = np.mean(
            [
                group[c].cast(pl.Float64, strict=False).fill_null(0.0).to_numpy().mean()
                for c in SIVEP_COMORBIDITY_FIELDS
                if c in group.columns
            ]
        )
        delays = []
        for row in group.select(
            "admission_date", "onset_date", "sample_date", "xray_date", "tomo_date"
        ).iter_rows(named=True):
            delay = sivep_delay_value(row)
            if delay is not None:
                delays.append(delay)
        delay_array = np.asarray(delays, dtype=float)
        early_imaging = float(
            np.mean(
                [
                    int(
                        (
                            row["xray_date"] is not None
                            and row["xray_date"] <= row["admission_date"]
                        )
                        or (
                            row["tomo_date"] is not None
                            and row["tomo_date"] <= row["admission_date"]
                        )
                    )
                    for row in group.select("admission_date", "xray_date", "tomo_date").iter_rows(
                        named=True
                    )
                    if row["admission_date"] is not None
                ]
                or [0.0]
            )
        )
        early_sample = float(
            np.mean(
                [
                    int(
                        row["sample_date"] is not None
                        and row["sample_date"] <= row["admission_date"]
                    )
                    for row in group.select("admission_date", "sample_date").iter_rows(named=True)
                    if row["admission_date"] is not None
                ]
                or [0.0]
            )
        )
        practice_documented = float(
            np.mean(
                [
                    float(
                        row["sample_date"] is not None
                        or row["xray_date"] is not None
                        or row["tomo_date"] is not None
                        or row["onset_date"] is not None
                    )
                    for row in group.select(
                        "sample_date", "xray_date", "tomo_date", "onset_date"
                    ).iter_rows(named=True)
                ]
                or [0.0]
            )
        )
        rows.append(
            {
                "hospitalid": hospital_id,
                "case_mix_age": _safe_mean(group["age_years"]),
                "case_mix_sex_male": _safe_mean(group["sex_male"]),
                "case_mix_comorbidity_burden": float(comorbidity_burden),
                "doc_completeness_clinical": float(1.0 - clinical_missing),
                "doc_completeness_practice": practice_documented,
                "unknown_share": float(clinical_missing),
                "early_imaging_rate": early_imaging,
                "early_sample_rate": early_sample,
                "onset_to_admission_q10": float(np.quantile(delay_array, 0.10))
                if delay_array.size
                else float("nan"),
                "onset_to_admission_q50": float(np.quantile(delay_array, 0.50))
                if delay_array.size
                else float("nan"),
                "onset_to_admission_q90": float(np.quantile(delay_array, 0.90))
                if delay_array.size
                else float("nan"),
                **base,
            }
        )
    if not rows:
        return pl.DataFrame(schema={"hospitalid": pl.String})
    frame = pl.DataFrame(rows)
    for column in HOSPITAL_FEATURE_COLUMNS:
        if column not in frame.columns:
            frame = frame.with_columns(pl.lit(float("nan")).alias(column))
    return frame.select(["hospitalid", *HOSPITAL_FEATURE_COLUMNS]).sort("hospitalid")


# ---------------------------------------------------------------------------
# Phase 3 design D3: practice residual (label-free)
# ---------------------------------------------------------------------------


def practice_residuals(
    frame: pl.DataFrame, events: Sequence[str], hospital_col: str = "hospitalid"
) -> pl.DataFrame:
    """Per hospital, observed event rate minus the rate expected from case mix.

    ``frame`` holds one row per patient with a 0/1 column per event and an
    ``{event}_expected`` column from a source model that sees the C view only.
    No outcome label is used.
    """
    return frame.group_by(hospital_col).agg(
        (pl.col(e).mean() - pl.col(f"{e}_expected").mean()).alias(f"{e}_residual")
        for e in events
    )


def practice_residual_rms(
    residuals: pl.DataFrame, events: Sequence[str], scale: dict[str, float]
) -> pl.DataFrame:
    """Add ``practice_residual_rms``: RMS over events of residual / source scale."""
    terms = [(pl.col(f"{e}_residual") / scale[e]) ** 2 for e in events]
    return residuals.with_columns(
        (pl.sum_horizontal(terms) / len(terms)).sqrt().alias("practice_residual_rms")
    )
