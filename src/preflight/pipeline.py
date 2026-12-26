"""Open-data pipeline summaries (code checks; never scientific results).

* SIVEP-Gripe T1: adapter with dictionary verification, Gate G0 metrics,
  label-free G1 eligibility with the pre-registered fallback order, and a
  small C/F feature smoke check.
* CinC 2019 T2: adapter for systems A/B, causal hourly windows at hours >=6,
  and a small C/V/F feature smoke check.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from preflight.adapters import (
    has_cinc2019_data,
    has_sivep_data,
    load_cinc2019_tables,
    load_sivep_tables,
    sivep_gate_g0,
)
from preflight.cohorts import (
    build_cinc_windows,
    resolve_sivep_g1,
)
from preflight.evaluation import evaluate_g2_heterogeneity, evaluate_g3_cpd_gain
from preflight.features import (
    CINC_LOOKBACK_HOURS,
    build_cinc_feature_table,
    build_sivep_view_table,
    cinc_feature_names,
    fit_cinc_gap_filler,
    fit_sivep_filler,
    sivep_feature_names,
)
from preflight.metrics import observed_expected_ratio, patient_weighted_auroc
from preflight.models import train_view_model
from preflight.splits import assign_development_split
from preflight.zfeatures import build_sivep_hospital_features


def summarise_sivep(
    raw_dir: str | Path,
    config: dict[str, Any],
    dictionary_path: str | Path | None = None,
    dictionary_tokens: set[str] | list[str] | tuple[str, ...] | None = None,
    facility_ids: set[str] | list[str] | None = None,
    portal_terms_allow_publication: bool | None = None,
    feature_smoke_records: int = 200,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """SIVEP-Gripe adapter, Gate G0/G1 checks and C/F feature smoke check."""
    data_cfg = config["data"]
    eligibility_cfg = config["eligibility"]
    resolved_dictionary = dictionary_path or data_cfg.get("dictionary_path")
    tables = load_sivep_tables(
        raw_dir,
        dictionary_path=resolved_dictionary,
        dictionary_tokens=dictionary_tokens,
        require_dictionary=bool(data_cfg.get("require_dictionary", True)),
    )
    records = tables.records
    window_start = str(data_cfg.get("window_start", "2022-01-01"))
    window_end = str(data_cfg.get("window_end", "2023-12-31"))
    portal_terms = (
        portal_terms_allow_publication
        if portal_terms_allow_publication is not None
        else data_cfg.get("portal_terms_allow_publication")
    )
    g0 = sivep_gate_g0(
        records,
        dictionary_verified=tables.dictionary_verified,
        portal_terms_allow_publication=portal_terms,
        facility_ids=facility_ids,
        start_year=int(window_start[:4]),
        end_year=int(window_end[:4]),
    )
    g1 = resolve_sivep_g1(
        records,
        min_hospitalisations=int(
            eligibility_cfg.get("min_hospitalisations", 300)
        ),
        min_hospitals=int(eligibility_cfg.get("min_hospitals_g1", 100)),
        fallback_min_hospitalisations=int(
            eligibility_cfg.get("fallback_min_hospitalisations", 200)
        ),
    )
    cohort = g1["cohort"]
    eligibility = g1["eligibility"]
    labelled = cohort.filter(pl.col("outcome_known"))
    lookback = int(config.get("features", {}).get("lookback_hours", 24))
    sample = cohort.head(feature_smoke_records)
    c_columns = 0
    f_columns = 0
    if not sample.is_empty():
        filler = fit_sivep_filler(sample, seed=int(config["seed"]))
        c_table = build_sivep_view_table(sample, filler, view="C")
        f_table = build_sivep_view_table(sample, filler, view="F")
        key_columns = {
            "record_id",
            "hospitalid",
            "admission_date",
            "quarter",
            "quarter_index",
            "y_t1",
            "outcome_known",
        }
        c_columns = len([c for c in c_table.columns if c not in key_columns])
        f_columns = len([c for c in f_table.columns if c not in key_columns])
    c_names, f_names = sivep_feature_names()
    hospital_rows: list[dict[str, Any]] = []
    for row in eligibility.iter_rows(named=True):
        hospital_rows.append(
            {
                "hospitalid": str(row["hospitalid"]),
                "n_patients": int(row["n_hospitalisations"]),
                "n_hospitalisations": int(row["n_hospitalisations"]),
                "eligible": bool(row["eligible"]),
            }
        )
    summary = {
        "open_data_only": True,
        "dataset": "sivep",
        "not_a_scientific_result": True,
        "n_raw_records": int(records.height),
        "dictionary_verified": bool(tables.dictionary_verified),
        "g0": g0,
        "g1_passed": bool(g1["passed"]),
        "g1_window": list(g1["window"]),
        "g1_min_hospitalisations": int(g1["min_hospitalisations"]),
        "g1_fallback_steps": list(g1["fallback_steps"]),
        "n_eligible_hospitals": int(g1["n_eligible_hospitals"]),
        "n_cohort_hospitalisations": int(cohort.height),
        "n_labelled_hospitalisations": int(labelled.height),
        "n_deaths": int(labelled.filter(pl.col("y_t1") == 1).height),
        "feature_smoke_records": int(sample.height),
        "c_feature_columns": int(c_columns),
        "f_feature_columns": int(f_columns),
        "declared_c_features": len(c_names),
        "declared_f_features": len(f_names),
        "lookback_hours": lookback,
    }
    return summary, hospital_rows


def summarise_cinc(
    raw_dir: str | Path,
    config: dict[str, Any],
    feature_smoke_windows: int = 200,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """CinC 2019 adapter, causal hourly windows and C/V/F feature smoke check."""
    data_cfg = config["data"]
    systems = tuple(str(s).upper() for s in data_cfg.get("systems", ["A", "B"]))
    tables = load_cinc2019_tables(raw_dir, systems=systems)
    windows = build_cinc_windows(
        tables.timeseries, min_hour=int(data_cfg.get("min_hour", 6))
    )
    lookback = int(config.get("features", {}).get("lookback_hours", CINC_LOOKBACK_HOURS))
    sample = windows.head(feature_smoke_windows)
    column_counts: dict[str, int] = {
        "c_feature_columns": 0,
        "v_feature_columns": 0,
        "f_feature_columns": 0,
    }
    if not sample.is_empty():
        filler = fit_cinc_gap_filler(
            tables.timeseries, tables.patients, seed=int(config["seed"])
        )
        key_columns = {"record_id", "hospitalid", "prediction_hour", "y_t2"}
        view_keys = (
            ("C", "c_feature_columns"),
            ("V", "v_feature_columns"),
            ("F", "f_feature_columns"),
        )
        for view, key in view_keys:
            table = build_cinc_feature_table(
                tables.timeseries,
                sample,
                tables.patients,
                filler,
                view=view,
                lookback_hours=lookback,
            )
            column_counts[key] = len([c for c in table.columns if c not in key_columns])
    system_rows: list[dict[str, Any]] = []
    for system in systems:
        system_patients = tables.patients.filter(pl.col("hospitalid") == system)
        system_windows = windows.filter(pl.col("hospitalid") == system)
        system_rows.append(
            {
                "hospitalid": system,
                "n_patients": int(system_patients.height),
                "n_windows": int(system_windows.height),
                "n_sepsis_events": int(system_windows.filter(pl.col("y_t2") == 1).height),
                "eligible": int(system_patients.height) > 0,
            }
        )
    summary = {
        "open_data_only": True,
        "dataset": "cinc2019",
        "not_a_scientific_result": True,
        "two_systems_only": True,
        "n_systems": len(systems),
        "n_records": int(tables.patients.height),
        "n_windows": int(windows.height),
        "n_sepsis_events": int(windows.filter(pl.col("y_t2") == 1).height),
        "feature_smoke_windows": int(sample.height),
        "lookback_hours": lookback,
        "declared_c_features": len(cinc_feature_names("C")),
        "declared_v_features": len(cinc_feature_names("V")),
        "declared_f_features": len(cinc_feature_names("F")),
        **column_counts,
    }
    return summary, system_rows


__all__ = [
    "has_cinc2019_data",
    "has_sivep_data",
    "summarise_cinc",
    "summarise_sivep",
]

def run_sivep_development_analysis(
    raw_dir: str | Path,
    config: dict[str, Any],
    dictionary_path: str | Path | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Train on ineligible hospitals and evaluate G2/G3 on development hospitals.

    Confirmatory hospitals are deliberately excluded here: their outcomes are
    not touched until code freeze and OSF preregistration.
    """
    data_cfg = config["data"]
    eligibility_cfg = config["eligibility"]
    feature_cfg = config.get("features", {})
    tables = load_sivep_tables(
        raw_dir,
        dictionary_path=dictionary_path or data_cfg.get("dictionary_path"),
        require_dictionary=bool(data_cfg.get("require_dictionary", True)),
    )
    g1 = resolve_sivep_g1(
        tables.records,
        min_hospitalisations=int(eligibility_cfg.get("min_hospitalisations", 300)),
        min_hospitals=int(eligibility_cfg.get("min_hospitals_g1", 100)),
        fallback_min_hospitalisations=int(
            eligibility_cfg.get("fallback_min_hospitalisations", 200)
        ),
    )
    if not g1["passed"]:
        raise ValueError("Gate G1 failed; development analysis is not meaningful")
    cohort = g1["cohort"].filter(pl.col("outcome_known"))
    eligible = set(g1["eligibility"].filter(pl.col("eligible"))["hospitalid"].to_list())
    hospital_ids = sorted(cohort["hospital_id"].unique().to_list())
    eligible = {h for h in eligible if h in hospital_ids}
    base = assign_development_split(
        hospital_ids,
        sorted(eligible),
        seed=int(config["seed"]),
        development_fraction=float(config["splits"]["development_fraction"]),
        confirmatory_fraction=float(config["splits"]["confirmatory_fraction"]),
    )
    development_ids = set(base.hospitals_in("development"))
    train_ids = [h for h in hospital_ids if h not in eligible]
    if not train_ids or not development_ids:
        raise ValueError("Development analysis needs ineligible training and development hospitals")
    source_records = cohort.filter(pl.col("hospital_id").is_in(train_ids))
    development_records = cohort.filter(pl.col("hospital_id").is_in(sorted(development_ids)))
    include_quarter = str(g1["window"][0]).startswith("2021")
    delay_in_clinical = bool(feature_cfg.get("delay_in_clinical", False))
    filler = fit_sivep_filler(source_records, seed=int(config["seed"]))

    source_c = build_sivep_view_table(
        source_records, filler, view="C", delay_in_clinical=delay_in_clinical,
        include_quarter=include_quarter,
    )
    source_f = build_sivep_view_table(
        source_records, filler, view="F", delay_in_clinical=delay_in_clinical,
        include_quarter=include_quarter,
    )
    dev_c = build_sivep_view_table(
        development_records, filler, view="C", delay_in_clinical=delay_in_clinical,
        include_quarter=include_quarter,
    )
    dev_f = build_sivep_view_table(
        development_records, filler, view="F", delay_in_clinical=delay_in_clinical,
        include_quarter=include_quarter,
    )
    model_cfg = config.get("models", {})
    model_kind = str(model_cfg.get("primary", "lightgbm"))
    calibration_fraction = float(model_cfg.get("calibration_fraction", 0.30))
    labels = source_records.select("record_id", "y_t1")
    model_c = train_view_model(
        source_c, labels, view="C", model_kind=model_kind, seed=int(config["seed"]),
        calibration_fraction=calibration_fraction,
    )
    model_f = train_view_model(
        source_f, labels, view="F", model_kind=model_kind, seed=int(config["seed"]),
        calibration_fraction=calibration_fraction,
    )
    source_predictions = pl.DataFrame(
        {
            "record_id": source_records["record_id"].to_numpy(),
            "hospitalid": source_records["hospital_id"].cast(pl.String).to_numpy(),
            "p_C": model_c.predict_proba(source_c),
            "p_F": model_f.predict_proba(source_f),
        }
    ).join(labels, on="record_id", how="left")
    dev_predictions = pl.DataFrame(
        {
            "record_id": development_records["record_id"].to_numpy(),
            "hospitalid": development_records["hospital_id"].cast(pl.String).to_numpy(),
            "p_C": model_c.predict_proba(dev_c),
            "p_F": model_f.predict_proba(dev_f),
        }
    )
    source_auroc = float(
        patient_weighted_auroc(
            source_predictions["y_t1"].to_numpy(), source_predictions["p_F"].to_numpy()
        )
    )

    z_h = build_sivep_hospital_features(
        development_records,
        dev_predictions,
        source_predictions=source_predictions,
        source_labels=labels,
    )
    joined = dev_predictions.join(
        development_records.select(
            "record_id", "hospital_id", "y_t1"
        ).rename({"hospital_id": "hospitalid"}),
        on="record_id",
        how="left",
    )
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
    for name, prob_column in (("auroc_F", "p_F"), ("auroc_C", "p_C")):
        per_hospital = [
            {
                "hospitalid": str(key[0]),
                name: patient_weighted_auroc(
                    group["y_t1"].to_numpy(), group[prob_column].to_numpy()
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
    metrics = metrics.join(pl.DataFrame(oe_rows), on="hospitalid", how="left")
    hospital_table = metrics.join(z_h, on="hospitalid", how="left")
    hospital_table = hospital_table.with_columns(pl.lit(source_auroc).alias("source_auroc"))

    g2 = evaluate_g2_heterogeneity(hospital_table)
    g3 = evaluate_g3_cpd_gain(hospital_table)
    summary = {
        "open_data_only": True,
        "dataset": "sivep",
        "stage": "M4_development_only",
        "confirmatory_hospitals_touched": False,
        "g1_window": list(g1["window"]),
        "n_eligible_hospitals": int(len(eligible)),
        "n_training_hospitals": int(len(train_ids)),
        "n_development_hospitals": int(len(development_ids)),
        "n_development_patients": int(development_records.height),
        "n_source_patients": int(source_records.height),
        "source_auroc": source_auroc,
        "model_kind": model_kind,
        "g2": g2,
        "g3": g3,
        "mean_e_F": float(np.nanmean(hospital_table["e_F"].to_numpy())),
        "mean_cpd_rms": float(np.nanmean(hospital_table["cpd_rms"].to_numpy())),
    }
    hospital_rows = [
        {**row, "n_patients": int(row["n_patients"])}
        for row in hospital_table.select(
            "hospitalid", "n_patients", "n_events", "e_F", "e_C", "auroc_F",
            "auroc_C", "oe_F", "cpd_rms", "cpd_rank_disagreement",
            "cpd_jaccard_top10", "mean_p_variance", "case_mix_age",
            "case_mix_sex_male", "case_mix_comorbidity_burden",
        ).to_dicts()
    ]
    return summary, hospital_rows

