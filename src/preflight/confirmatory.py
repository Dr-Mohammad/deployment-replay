"""Study 1 confirmatory SIVEP analysis, implemented after OSF preregistration.

This module adds no scientific rule. It implements the recipe frozen in
``paper/preregistration.md`` and recorded by the ``prereg`` tag:

* the training pool is ineligible plus development hospitals;
* confirmatory hospitals are re-split 200 times into B/C/D = 35/40/25%;
* C/F models and all imputers are fitted on source patients only;
* Z_h is label-free and includes the three CPD measures;
* alpha = 0.10, H3 at alpha/2, scope abstention at p < 0.05;
* controlled shifts preserve labels and draw strengths independently of role.

Registration: OSF Preregistration ``j254u`` (https://osf.io/j254u/).
The ``prereg`` git tag points at the code/config frozen at submission; this
module was added afterwards solely to execute that frozen plan.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from preflight.adapters import load_sivep_tables, sivep_gate_g0
from preflight.baselines import build_forecasters
from preflight.cohorts import resolve_sivep_g1
from preflight.config import load_config
from preflight.conformal import SplitConformalUpper
from preflight.evaluation import (
    evaluate_h1,
    evaluate_h2,
    evaluate_h3,
    evaluate_h4,
    evaluate_resplits,
    evaluate_secondary_targets,
)
from preflight.features import build_sivep_view_table, fit_sivep_filler
from preflight.metrics import observed_expected_ratio, patient_weighted_auroc
from preflight.models import fit_seed_pair, train_view_model
from preflight.report import export_aggregates_json
from preflight.scope import ScopeCheck
from preflight.shifts import apply_shift, build_shift_plan
from preflight.splits import assign_development_split, resplit_confirmatory
from preflight.zfeatures import HOSPITAL_FEATURE_COLUMNS, build_sivep_hospital_features

warnings.filterwarnings(
    "ignore",
    message="The covariance matrix associated to your dataset is not full rank",
    category=UserWarning,
)

PREREGISTRATION_ID = "j254u"
NOVEL_SHIFT_FAMILY = "documentation"
NOVEL_SHIFT_LOC = 0.90
NOVEL_SHIFT_SCALE = 0.05
NOVEL_SHIFT_SEED_OFFSET = 997


def _jsonable(value: Any) -> Any:
    """Convert numpy/polars scalars to plain JSON values."""
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _calibration_record_ids(
    records: pl.DataFrame, seed: int, calibration_fraction: float
) -> set[int]:
    """Reproduce the held-out source patients used by ``train_view_model``."""
    patients = records["record_id"].unique().sort().to_numpy()
    if patients.size < 3:
        raise ValueError("At least three source patients are needed for calibration")
    rng = np.random.default_rng(int(seed))
    shuffled = patients[rng.permutation(patients.size)]
    n_cal = max(1, int(round(float(calibration_fraction) * shuffled.size)))
    n_cal = min(n_cal, shuffled.size - 1)
    return {int(value) for value in shuffled[:n_cal]}


def _prediction_frame(
    records: pl.DataFrame,
    p_c: np.ndarray | None = None,
    p_f: np.ndarray | None = None,
    p_f_seed: np.ndarray | None = None,
) -> pl.DataFrame:
    """Build the record-level prediction frame consumed by Z_h."""
    frame = pl.DataFrame(
        {
            "record_id": records["record_id"].to_numpy(),
            "hospitalid": records["hospital_id"].cast(pl.String).to_numpy(),
        }
    )
    if p_c is not None:
        frame = frame.with_columns(pl.Series("p_C", np.asarray(p_c, dtype=float)))
    if p_f is not None:
        frame = frame.with_columns(pl.Series("p_F", np.asarray(p_f, dtype=float)))
    if p_f_seed is not None:
        frame = frame.with_columns(pl.Series("p_F_seed", np.asarray(p_f_seed, dtype=float)))
    return frame


def _map_by_record(
    records: pl.DataFrame, lookup: pl.DataFrame, columns: Sequence[str]
) -> pl.DataFrame:
    """Attach previously computed predictions to records by record_id."""
    keys = lookup.select("record_id", *columns).unique(
        subset=["record_id"], keep="first", maintain_order=True
    )
    base = records.select(
        "record_id", pl.col("hospital_id").cast(pl.String).alias("hospitalid")
    )
    return base.join(keys, on="record_id", how="left")


def _hospital_metrics(
    records: pl.DataFrame, predictions: pl.DataFrame, source_auroc: float
) -> pl.DataFrame:
    """Patient-weighted hospital error, AUROC and O/E for views C and F."""
    joined = predictions.join(
        records.select(
            "record_id",
            pl.col("hospital_id").cast(pl.String).alias("hospitalid"),
            "y_t1",
        ),
        on=["record_id", "hospitalid"],
        how="inner",
    )
    if joined.is_empty():
        raise ValueError("No labelled records after joining predictions")
    metrics = (
        joined.group_by("hospitalid")
        .agg(
            pl.len().cast(pl.Int64).alias("n_patients"),
            pl.col("y_t1").sum().cast(pl.Int64).alias("n_events"),
            ((pl.col("y_t1") - pl.col("p_F")) ** 2).mean().alias("brier_F"),
            ((pl.col("y_t1") - pl.col("p_C")) ** 2).mean().alias("brier_C"),
        )
        .with_columns(
            pl.col("brier_F").sqrt().alias("e_F"),
            pl.col("brier_C").sqrt().alias("e_C"),
        )
    )
    for name, probability_column in (("auroc_F", "p_F"), ("auroc_C", "p_C")):
        per_hospital = [
            {
                "hospitalid": str(key[0]),
                name: patient_weighted_auroc(
                    group["y_t1"].to_numpy(), group[probability_column].to_numpy()
                ),
            }
            for key, group in joined.group_by("hospitalid")
        ]
        metrics = metrics.join(pl.DataFrame(per_hospital), on="hospitalid", how="left")
    oe_rows = [
        {
            "hospitalid": str(key[0]),
            "oe_F": observed_expected_ratio(
                group["y_t1"].to_numpy(), group["p_F"].to_numpy()
            ),
        }
        for key, group in joined.group_by("hospitalid")
    ]
    return metrics.join(pl.DataFrame(oe_rows), on="hospitalid", how="left").with_columns(
        pl.lit(float(source_auroc)).alias("source_auroc")
    )


def _hospital_table(
    records: pl.DataFrame,
    predictions: pl.DataFrame,
    source_predictions: pl.DataFrame,
    source_labels: pl.DataFrame,
    source_auroc: float,
) -> pl.DataFrame:
    z_h = build_sivep_hospital_features(
        records,
        predictions,
        source_predictions=source_predictions,
        source_labels=source_labels,
        p_seed_col="p_F_seed" if "p_F_seed" in predictions.columns else None,
    )
    metrics = _hospital_metrics(records, predictions, source_auroc)
    return metrics.join(z_h, on="hospitalid", how="left").sort("hospitalid")


def _frame_dicts(frame: pl.DataFrame) -> list[dict[str, Any]]:
    return [_jsonable(row) for row in frame.to_dicts()]


def _mean_summary(frame: pl.DataFrame, columns: Sequence[str]) -> dict[str, Any]:
    if frame.is_empty():
        return {column: None for column in columns}
    return {
        column: _jsonable(float(frame[column].mean())) if column in frame.columns else None
        for column in columns
    }


def _feature_matrix(table: pl.DataFrame, feature_columns: Sequence[str]) -> np.ndarray:
    if not feature_columns:
        return np.empty((table.height, 0), dtype=float)
    return (
        table.select(
            [
                pl.col(column).cast(pl.Float64, strict=False).fill_null(float("nan"))
                for column in feature_columns
            ]
        )
        .to_numpy()
        .astype(float)
    )


def _certificate_rows_for_resplit(
    hospital_table: pl.DataFrame,
    assignment: Any,
    feature_columns: Sequence[str],
    source_error: float,
    alpha: float,
    ridge_alpha: float,
    scope_threshold: float,
) -> list[dict[str, Any]]:
    """Export per-hospital certificates for one fixed B/C/D re-split.

    This is a reporting diagnostic only: it replays the frozen conformal
    recipe and does not alter the fitted models, roles, hypotheses or scores.
    """
    B = hospital_table.filter(pl.col("hospitalid").is_in(assignment.hospitals_in("B")))
    C = hospital_table.filter(pl.col("hospitalid").is_in(assignment.hospitals_in("C")))
    D = hospital_table.filter(pl.col("hospitalid").is_in(assignment.hospitals_in("D"))).sort(
        "hospitalid"
    )
    if B.is_empty() or C.is_empty() or D.is_empty():
        return []
    Z_B = _feature_matrix(B, feature_columns)
    Z_C = _feature_matrix(C, feature_columns)
    Z_D = _feature_matrix(D, feature_columns)
    e_F_B = B["e_F"].to_numpy().astype(float)
    e_F_C = C["e_F"].to_numpy().astype(float)
    e_F_D = D["e_F"].to_numpy().astype(float)

    scope_p = np.full(D.height, np.nan, dtype=float)
    in_scope = np.ones(D.height, dtype=bool)
    if feature_columns and C.height >= 3:
        try:
            scope = ScopeCheck(threshold=scope_threshold).fit(Z_C)
            scope_p = scope.p_values(Z_D)
            in_scope = ~scope.abstain(Z_D)
        except (ValueError, np.linalg.LinAlgError):
            pass

    rows: list[dict[str, Any]] = []
    methods = build_forecasters(
        list(feature_columns), source_error=source_error, ridge_alpha=ridge_alpha
    )
    for method_name, forecaster in methods.items():
        try:
            certificate = SplitConformalUpper(
                copy.deepcopy(forecaster), alpha=alpha
            ).fit(Z_B, e_F_B, Z_C, e_F_C)
            upper = certificate.predict_upper(Z_D)
        except (ValueError, RuntimeError, KeyError):
            continue
        for index, row in enumerate(D.iter_rows(named=True)):
            rows.append(
                {
                    "resplit": 0,
                    "method": method_name,
                    "hospitalid": str(row["hospitalid"]),
                    "n_patients": int(row["patient_count"]),
                    "e_F": float(e_F_D[index]),
                    "upper": float(upper[index]),
                    "slack": float(upper[index] - e_F_D[index]),
                    "covered": bool(e_F_D[index] <= upper[index]),
                    "in_scope": bool(in_scope[index]),
                    "scope_p": float(scope_p[index]),
                    "role": "D",
                }
            )
    return rows


def run_confirmatory_analysis(
    raw_dir: str | Path,
    config: Mapping[str, Any],
    dictionary_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run the preregistered Study 1 confirmatory analysis on real open SIVEP data.

    No threshold, hypothesis or cohort rule is evaluated here for the first
    time: all of them were fixed before OSF submission ``j254u``.
    """
    data_cfg = config["data"]
    eligibility_cfg = config["eligibility"]
    feature_cfg = config["features"]
    split_cfg = config["splits"]
    conformal_cfg = config["conformal"]
    model_cfg = config["models"]
    shift_cfg = config["shifts"]
    seed = int(config["seed"])

    tables = load_sivep_tables(
        raw_dir,
        dictionary_path=dictionary_path or data_cfg.get("dictionary_path"),
        require_dictionary=bool(data_cfg.get("require_dictionary", True)),
    )
    window_start = str(data_cfg.get("window_start", "2022-01-01"))
    window_end = str(data_cfg.get("window_end", "2023-12-31"))
    g0 = sivep_gate_g0(
        tables.records,
        dictionary_verified=tables.dictionary_verified,
        portal_terms_allow_publication=bool(
            data_cfg.get("portal_terms_allow_publication", False)
        ),
        start_year=int(window_start[:4]),
        end_year=int(window_end[:4]),
    )
    if not g0["passed"]:
        raise ValueError(f"Gate G0 failed; confirmatory analysis stopped: {g0}")
    g1 = resolve_sivep_g1(
        tables.records,
        min_hospitalisations=int(eligibility_cfg.get("min_hospitalisations", 300)),
        min_hospitals=int(eligibility_cfg.get("min_hospitals_g1", 100)),
        fallback_min_hospitalisations=int(
            eligibility_cfg.get("fallback_min_hospitalisations", 200)
        ),
    )
    if not g1["passed"]:
        raise ValueError("Gate G1 failed; confirmatory analysis stopped")

    cohort = g1["cohort"].filter(pl.col("outcome_known"))
    eligible = {
        str(value)
        for value in g1["eligibility"].filter(pl.col("eligible"))["hospitalid"].to_list()
    }
    hospital_ids = sorted(str(value) for value in cohort["hospital_id"].unique().to_list())
    eligible = {hospital_id for hospital_id in eligible if hospital_id in hospital_ids}
    base = assign_development_split(
        hospital_ids,
        sorted(eligible),
        seed=seed,
        development_fraction=float(split_cfg.get("development_fraction", 0.30)),
        confirmatory_fraction=float(split_cfg.get("confirmatory_fraction", 0.70)),
    )
    development_ids = set(base.hospitals_in("development"))
    confirmatory_ids = set(base.hospitals_in("confirmatory"))
    train_ids = [h for h in hospital_ids if h not in eligible] + sorted(development_ids)
    if not train_ids or not confirmatory_ids:
        raise ValueError("Confirmatory analysis needs training and confirmatory hospitals")

    calibration_fraction = float(model_cfg.get("calibration_fraction", 0.30))
    all_source_records = cohort.filter(pl.col("hospital_id").is_in(train_ids))
    calibration_ids = _calibration_record_ids(all_source_records, seed, calibration_fraction)
    source_records = all_source_records.filter(~pl.col("record_id").is_in(sorted(calibration_ids)))
    source_calibration = all_source_records.filter(
        pl.col("record_id").is_in(sorted(calibration_ids))
    )
    confirmatory_records = cohort.filter(pl.col("hospital_id").is_in(sorted(confirmatory_ids)))
    labels = all_source_records.select("record_id", "y_t1")

    filler = fit_sivep_filler(source_records, seed=seed)
    delay_in_clinical = bool(feature_cfg.get("delay_in_clinical", False))
    include_quarter = str(g1["window"][0]).startswith("2021")

    def _views(records: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
        return (
            build_sivep_view_table(
                records,
                filler,
                view="C",
                delay_in_clinical=delay_in_clinical,
                include_quarter=include_quarter,
            ),
            build_sivep_view_table(
                records,
                filler,
                view="F",
                delay_in_clinical=delay_in_clinical,
                include_quarter=include_quarter,
            ),
        )

    source_c, source_f = _views(source_records)
    calibration_c, calibration_f = _views(source_calibration)
    model_kind = str(model_cfg.get("primary", "lightgbm"))
    model_c = train_view_model(
        source_c,
        labels,
        view="C",
        model_kind=model_kind,
        seed=seed,
        calibration_fraction=calibration_fraction,
    )
    model_f = train_view_model(
        source_f,
        labels,
        view="F",
        model_kind=model_kind,
        seed=seed,
        calibration_fraction=calibration_fraction,
    )
    _model_seed_b, model_seed_b = fit_seed_pair(
        source_f,
        labels,
        view="F",
        model_kind=model_kind,
        seed_a=seed,
        seed_b=seed + 1,
        calibration_fraction=calibration_fraction,
        feature_names=model_f.feature_names,
    )

    p_c_cal = model_c.predict_proba(calibration_c)
    p_f_cal = model_f.predict_proba(calibration_f)
    source_predictions = _prediction_frame(source_calibration, p_c=p_c_cal, p_f=p_f_cal)
    source_labels = source_calibration.select("record_id", "y_t1")
    source_auroc = float(
        patient_weighted_auroc(
            source_labels["y_t1"].to_numpy(), source_predictions["p_F"].to_numpy()
        )
    )
    source_error = float(
        np.sqrt(
            np.mean(
                (
                    source_labels["y_t1"].to_numpy()
                    - source_predictions["p_F"].to_numpy()
                )
                ** 2
            )
        )
    )

    conf_c, conf_f = _views(confirmatory_records)
    p_c = model_c.predict_proba(conf_c)
    p_f = model_f.predict_proba(conf_f)
    p_f_seed = model_seed_b.predict_proba(conf_f)
    predictions = _prediction_frame(
        confirmatory_records, p_c=p_c, p_f=p_f, p_f_seed=p_f_seed
    )
    hospital_table = _hospital_table(
        confirmatory_records, predictions, source_predictions, source_labels, source_auroc
    )

    resplits = resplit_confirmatory(
        hospital_ids,
        sorted(confirmatory_ids),
        seed=seed,
        n_resplits=int(split_cfg.get("n_resplits", 200)),
        b_fraction=float(split_cfg.get("b_fraction", 0.35)),
        c_fraction=float(split_cfg.get("c_fraction", 0.40)),
        d_fraction=float(split_cfg.get("d_fraction", 0.25)),
    )
    alpha = float(conformal_cfg.get("alpha", 0.10))
    ridge_alpha = float(conformal_cfg.get("ridge_alpha", 1.0))
    scope_threshold = float(conformal_cfg.get("scope_threshold", 0.05))
    features = list(HOSPITAL_FEATURE_COLUMNS)
    method_kwargs = dict(
        alpha=alpha,
        ridge_alpha=ridge_alpha,
        h3_alpha=float(conformal_cfg.get("h3_alpha", alpha / 2.0)),
        min_calibration_hospitals_h3=int(
            conformal_cfg.get("min_calibration_hospitals_h3", 19)
        ),
        deployment_max_error=float(conformal_cfg.get("deployment_max_error", 0.30)),
        source_auroc=source_auroc,
        source_error=source_error,
        scope_threshold=scope_threshold,
    )
    method_frame, method_summary, h3_frame = evaluate_resplits(
        hospital_table, resplits, features, **method_kwargs
    )
    secondary = evaluate_secondary_targets(
        hospital_table, resplits, features, alpha=alpha, ridge_alpha=ridge_alpha
    )
    h1 = evaluate_h1(method_summary, alpha=alpha)
    h2 = evaluate_h2(hospital_table)
    h3 = evaluate_h3(h3_frame)
    method_summary_rows = _frame_dicts(method_summary)
    certificate_rows = _certificate_rows_for_resplit(
        hospital_table,
        resplits[0],
        features,
        source_error,
        alpha,
        ridge_alpha,
        scope_threshold,
    )
    best_method = (
        min(
            (
                row
                for row in method_summary_rows
                if row.get("mean_slack") is not None and row.get("coverage") is not None
            ),
            key=lambda row: float(row["mean_slack"]),
            default=None,
        )
        if method_summary_rows
        else None
    )

    # Controlled label-preserving shifts. Strengths are drawn independently of
    # role; only the novel regime restricts them to the test hospitals.
    strength_cfg = shift_cfg.get("strength", {})
    shift_params = {
        "loc": float(strength_cfg.get("loc", 0.5)),
        "scale": float(strength_cfg.get("scale", 0.2)),
        "low": float(strength_cfg.get("low", 0.0)),
        "high": float(strength_cfg.get("high", 1.0)),
    }
    shift_results: list[dict[str, Any]] = []
    for family in shift_cfg.get("families", ["documentation", "ordering", "timing", "decoy"]):
        strengths = build_shift_plan(
            sorted(confirmatory_ids), str(family), seed, **shift_params
        )
        shifted_records = apply_shift(
            confirmatory_records, strengths, str(family), seed=seed
        )
        if str(family) == "decoy":
            # Case-mix reweighting resamples rows; each record keeps its model
            # prediction because the model and its inputs are unchanged.
            shifted_predictions = _map_by_record(
                shifted_records, predictions, ("p_C", "p_F", "p_F_seed")
            )
        else:
            _shifted_c, shifted_f = _views(shifted_records)
            shifted_p_f = model_f.predict_proba(shifted_f)
            shifted_predictions = _map_by_record(
                shifted_records, predictions, ("p_C", "p_F_seed")
            ).with_columns(pl.Series("p_F", shifted_p_f))
        shifted_base = _hospital_table(
            shifted_records,
            shifted_predictions,
            source_predictions,
            source_labels,
            source_auroc,
        )
        shifted_table = shifted_base.with_columns(
            pl.Series(
                "practice_shift",
                [float(strengths.get(str(h), 0.0)) for h in shifted_base["hospitalid"]],
                dtype=pl.Float64,
            )
        )
        shift_h4 = evaluate_h4(shifted_table)
        shift_methods: dict[str, Any] = {}
        shifted_method_frame = pl.DataFrame()
        cpd_methods = {
            name: forecaster
            for name, forecaster in build_forecasters(
                features, source_error=source_error, ridge_alpha=ridge_alpha
            ).items()
            if name == "cpd_ridge"
        }
        if cpd_methods:
            shifted_method_frame, shifted_summary, _ = evaluate_resplits(
                shifted_table,
                resplits,
                features,
                methods=cpd_methods,
                h3=False,
                **method_kwargs,
            )
            shift_methods = _summary_by_method(shifted_summary)
        shift_results.append(
            {
                "family": str(family),
                "h4": _jsonable(shift_h4),
                "mean_cpd_rms": _jsonable(
                    float(np.nanmean(shifted_table["cpd_rms"].to_numpy()))
                ),
                "mean_e_F": _jsonable(float(np.nanmean(shifted_table["e_F"].to_numpy()))),
                "cpd_ridge": shift_methods.get("cpd_ridge", {}),
                "mean_practice_shift": _jsonable(
                    float(np.mean(list(strengths.values())))
                ),
                "n_shifted_hospitals": int(sum(value > 0.0 for value in strengths.values())),
                "n_resplits": int(shifted_method_frame.height // max(len(shift_methods), 1))
                if shift_methods
                else 0,
            }
        )

    # Novel regime: one pre-specified family (documentation) at a magnitude
    # absent from calibration and applied only to the first split's D hospitals.
    novel_assignment = resplits[0]
    novel_strengths = build_shift_plan(
        sorted(confirmatory_ids),
        NOVEL_SHIFT_FAMILY,
        seed + NOVEL_SHIFT_SEED_OFFSET,
        roles=novel_assignment.roles,
        novel_shift=True,
        loc=NOVEL_SHIFT_LOC,
        scale=NOVEL_SHIFT_SCALE,
        low=0.0,
        high=1.0,
    )
    novel_ids = set(novel_assignment.hospitals_in("D"))
    novel_records = confirmatory_records.filter(
        pl.col("hospital_id").cast(pl.String).is_in(sorted(novel_ids))
    )
    novel_shifted = apply_shift(
        novel_records, novel_strengths, NOVEL_SHIFT_FAMILY, seed=seed
    )
    _novel_c, novel_f = _views(novel_shifted)
    novel_p_f = model_f.predict_proba(novel_f)
    novel_predictions = _map_by_record(
        novel_shifted, predictions, ("p_C", "p_F_seed")
    ).with_columns(pl.Series("p_F", novel_p_f))
    novel_table = _hospital_table(
        novel_shifted, novel_predictions, source_predictions, source_labels, source_auroc
    )
    baseline_novel = hospital_table.filter(pl.col("hospitalid").is_in(sorted(novel_ids)))
    combined_novel = pl.concat(
        [
            hospital_table.filter(~pl.col("hospitalid").is_in(sorted(novel_ids))),
            novel_table,
        ],
        how="vertical",
    ).sort("hospitalid")
    baseline_rows, _, _ = evaluate_resplits(
        hospital_table, [novel_assignment], features, **method_kwargs
    )
    novel_rows, _, _ = evaluate_resplits(
        combined_novel, [novel_assignment], features, **method_kwargs
    )
    cpd_baseline = baseline_rows.filter(pl.col("method") == "cpd_ridge")
    cpd_novel = novel_rows.filter(pl.col("method") == "cpd_ridge")
    novel_summary = {
        "family": NOVEL_SHIFT_FAMILY,
        "strength_distribution": {
            "loc": NOVEL_SHIFT_LOC,
            "scale": NOVEL_SHIFT_SCALE,
            "only_role": "D",
        },
        "n_test_hospitals": int(len(novel_ids)),
        "n_shifted_hospitals": int(
            sum(novel_strengths.get(h, 0.0) > 0.0 for h in novel_ids)
        ),
        "baseline_coverage": _jsonable(float(cpd_baseline["coverage"].mean()))
        if not cpd_baseline.is_empty()
        else None,
        "novel_coverage": _jsonable(float(cpd_novel["coverage"].mean()))
        if not cpd_novel.is_empty()
        else None,
        "baseline_abstention_rate": _jsonable(
            float(cpd_baseline["abstention_rate"].mean())
        )
        if not cpd_baseline.is_empty()
        else None,
        "novel_abstention_rate": _jsonable(float(cpd_novel["abstention_rate"].mean()))
        if not cpd_novel.is_empty()
        else None,
        "mean_cpd_rms_baseline": _jsonable(
            float(np.nanmean(baseline_novel["cpd_rms"].to_numpy()))
        ),
        "mean_cpd_rms_novel": _jsonable(
            float(np.nanmean(novel_table["cpd_rms"].to_numpy()))
        ),
        "mean_e_F_baseline": _jsonable(
            float(np.nanmean(baseline_novel["e_F"].to_numpy()))
        ),
        "mean_e_F_novel": _jsonable(float(np.nanmean(novel_table["e_F"].to_numpy()))),
    }

    export_columns = list(
        dict.fromkeys(
            [
                "hospitalid",
                "n_patients",
                "n_events",
                "e_F",
                "e_C",
                "brier_F",
                "brier_C",
                "auroc_F",
                "auroc_C",
                "oe_F",
                *HOSPITAL_FEATURE_COLUMNS,
            ]
        )
    )
    hospital_rows = []
    for row in hospital_table.select(
        [column for column in export_columns if column in hospital_table.columns]
    ).to_dicts():
        hospital_rows.append(_jsonable(row))

    summary: dict[str, Any] = {
        "open_data_only": True,
        "dataset": "sivep",
        "stage": "M6_confirmatory",
        "preregistration_id": PREREGISTRATION_ID,
        "preregistration_url": f"https://osf.io/{PREREGISTRATION_ID}/",
        "g0_passed": bool(g0["passed"]),
        "g1_window": list(g1["window"]),
        "g1_fallback_steps": list(g1["fallback_steps"]),
        "n_eligible_hospitals": int(len(eligible)),
        "n_training_hospitals": int(len(train_ids)),
        "n_development_hospitals": int(len(development_ids)),
        "n_confirmatory_hospitals": int(len(confirmatory_ids)),
        "n_source_fit_patients": int(source_records.height),
        "n_source_calibration_patients": int(source_calibration.height),
        "n_confirmatory_patients": int(confirmatory_records.height),
        "source_auroc": source_auroc,
        "source_error": _jsonable(source_error),
        "model_kind": model_kind,
        "alpha": alpha,
        "n_resplits_requested": int(split_cfg.get("n_resplits", 200)),
        "n_resplits_evaluated": int(method_frame["resplit"].n_unique())
        if not method_frame.is_empty()
        else 0,
        "feature_columns": features,
        "h1": _jsonable(h1),
        "h2": _jsonable(h2),
        "h3": _jsonable(h3),
        "best_method_by_mean_slack": _jsonable(best_method),
        "method_summary_rows": method_summary_rows,
        "certificate_rows": [_jsonable(row) for row in certificate_rows],
        "h3_rows": _frame_dicts(h3_frame),
        "secondary_summary": _mean_summary(
            secondary, ("auroc_lower_coverage", "oe_interval_coverage")
        ),
        "secondary_rows": _frame_dicts(secondary),
        "controlled_shifts": _jsonable(shift_results),
        "novel_shift": _jsonable(novel_summary),
        "mean_e_F": _jsonable(float(np.nanmean(hospital_table["e_F"].to_numpy()))),
        "mean_cpd_rms": _jsonable(float(np.nanmean(hospital_table["cpd_rms"].to_numpy()))),
    }
    return {"summary": summary, "hospital_rows": hospital_rows}


def _summary_by_method(frame: pl.DataFrame) -> dict[str, dict[str, Any]]:
    if frame.is_empty():
        return {}
    return {
        str(row["method"]): {
            key: _jsonable(value) for key, value in row.items() if key != "method"
        }
        for row in frame.to_dicts()
    }


def write_outputs(payload: dict[str, Any], export_dir: str | Path) -> Path:
    """Write the suppressed hospital aggregate with the full summary as metadata."""
    output_path = Path(export_dir) / "sivep_confirmatory.json"
    export_aggregates_json(
        payload["hospital_rows"],
        output_path,
        metadata={
            "open_data_only": True,
            "dataset": "sivep",
            "milestone": "M6",
            "preregistration_id": PREREGISTRATION_ID,
            "note": "Confirmatory preregistered analysis; unknown results are not filled in.",
            "summary": _jsonable(payload["summary"]),
        },
    )
    return output_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m preflight.confirmatory",
        description="M6 confirmatory SIVEP analysis (preregistration j254u)",
    )
    parser.add_argument("--config", default="configs/sivep.yaml")
    parser.add_argument("--export-aggregates", default="results/agg")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = load_config(args.config)
    if str(config["data"].get("mode")) != "sivep":
        raise SystemExit("Confirmatory analysis requires data.mode: sivep")
    payload = run_confirmatory_analysis(
        Path(str(config["data"].get("raw_dir", "data/raw/sivep"))), config
    )
    output_path = write_outputs(payload, args.export_aggregates)
    print(json.dumps(_jsonable(payload["summary"]), indent=2, sort_keys=True))
    print(f"Wrote {output_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
