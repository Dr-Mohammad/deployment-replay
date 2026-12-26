"""T2 cross-system evaluation on open PhysioNet/CinC 2019 systems A and B.

Two systems only, so no hospital-population guarantee is claimed. For each
direction (train on A test on B, and the reverse) this module fits source-only
gap fillers, C/V/F LightGBM models (plus logistic-regression robustness checks
and a seed-pair F model), evaluates cross-system transport, record-level
label-free signals, and controlled laboratory practice shifts (thin labs,
delay labs, measurement frequency).
"""

from __future__ import annotations

import argparse
import math
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from preflight.adapters import load_cinc2019_tables
from preflight.cohorts import build_cinc_windows
from preflight.config import load_config
from preflight.disagreement import clinical_practice_disagreement
from preflight.features import (
    CINC_LOOKBACK_HOURS,
    build_cinc_feature_tables_vectorised,
    fit_cinc_gap_filler,
)
from preflight.metrics import (
    observed_expected_ratio,
    patient_weighted_auroc,
    patient_weighted_brier,
    patient_weighted_mean,
    spearman_correlation,
)
from preflight.models import train_view_model
from preflight.report import export_aggregates_json
from preflight.shifts import apply_cinc_shift
from preflight.zfeatures import _source_atc_threshold

T2_VIEWS: tuple[str, ...] = ("C", "V", "F")
SHIFT_FAMILIES: tuple[str, ...] = ("thin_labs", "delay_labs", "frequency")
SHIFT_STRENGTHS: tuple[float, ...] = (0.25, 0.50, 0.75, 1.00)


def _jsonable(value: Any) -> Any:
    if isinstance(value, (np.floating, np.integer)):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _prediction_metrics(
    y_true: np.ndarray, probabilities: np.ndarray, patient_ids: np.ndarray
) -> dict[str, Any]:
    brier = patient_weighted_brier(y_true, probabilities, patient_ids)
    return {
        "auroc": _jsonable(patient_weighted_auroc(y_true, probabilities, patient_ids)),
        "brier": _jsonable(brier),
        "rmse": _jsonable(float(np.sqrt(max(brier, 0.0)))),
        "oe_ratio": _jsonable(observed_expected_ratio(y_true, probabilities, patient_ids)),
        "mean_p": _jsonable(patient_weighted_mean(probabilities, patient_ids)),
        "event_rate": _jsonable(patient_weighted_mean(y_true, patient_ids)),
    }


def _predict_frame(
    tables: dict[str, pl.DataFrame],
    models: dict[str, Any],
) -> pl.DataFrame:
    base = tables["F"].select(
        "record_id", "hospitalid", "prediction_hour", "y_t2"
    )
    columns = [
        pl.Series("p_C", models["C"].predict_proba(tables["C"])),
        pl.Series("p_V", models["V"].predict_proba(tables["V"])),
        pl.Series("p_F", models["F"].predict_proba(tables["F"])),
        pl.Series("p_F_seed", models["F_seed"].predict_proba(tables["F"])),
    ]
    return base.with_columns(columns)


def _summarise_predictions(
    predictions: pl.DataFrame,
    model_kind: str = "lightgbm",
) -> dict[str, Any]:
    y = predictions["y_t2"].cast(pl.Float64).to_numpy()
    ids = predictions["record_id"].to_numpy()
    p_c = predictions["p_C"].to_numpy()
    p_v = predictions["p_V"].to_numpy()
    p_f = predictions["p_F"].to_numpy()
    out: dict[str, Any] = {
        "n_windows": int(predictions.height),
        "n_patients": int(predictions["record_id"].n_unique()),
        "n_events": int(predictions["y_t2"].sum()),
    }
    for view, p in (("C", p_c), ("V", p_v), ("F", p_f)):
        metrics = _prediction_metrics(y, p, ids)
        if view == "F":
            cpd = clinical_practice_disagreement(p_f, p_c, patient_ids=ids)
            metrics.update(cpd.as_dict())
            cpd_v = clinical_practice_disagreement(p_f, p_v, patient_ids=ids)
            metrics["cpd_vs_v_rms"] = _jsonable(cpd_v.rms)
        out[view] = metrics
    out["model_kind"] = model_kind
    return out


def _record_signal_correlations(
    predictions: pl.DataFrame, atc_threshold: float
) -> dict[str, Any]:
    frame = predictions.with_columns(
        ((pl.col("y_t2").cast(pl.Float64) - pl.col("p_F")) ** 2).alias("_err2"),
        ((pl.col("p_F") - pl.col("p_C")) ** 2).alias("_cpd2"),
        (pl.col("p_F") * (1.0 - pl.col("p_F"))).alias("_var"),
        ((2.0 * pl.col("p_F") - 1.0).abs()).alias("_doc"),
        (pl.max_horizontal(pl.col("p_F"), 1.0 - pl.col("p_F")) >= atc_threshold)
        .cast(pl.Float64)
        .alias("_atc"),
        ((pl.col("p_F") - pl.col("p_F_seed")) ** 2).alias("_seed2"),
    )
    records = frame.group_by("record_id").agg(
        pl.col("_err2").mean().sqrt().alias("rmse_F"),
        pl.col("_cpd2").mean().sqrt().alias("cpd_rms"),
        pl.col("_var").mean().sqrt().alias("self_confidence"),
        pl.col("_doc").mean().alias("doc"),
        pl.col("_atc").mean().alias("atc"),
        pl.col("_seed2").mean().sqrt().alias("seed_disagreement"),
        pl.len().alias("n_windows"),
    )
    rho = {
        signal: _jsonable(
            spearman_correlation(
                records[signal].to_numpy(), records["rmse_F"].to_numpy()
            )
        )
        for signal in (
            "cpd_rms",
            "self_confidence",
            "doc",
            "atc",
            "seed_disagreement",
        )
    }
    return {
        "n_records": int(records.height),
        "spearman_with_record_rmse": rho,
        "mean_record_rmse": _jsonable(float(records["rmse_F"].mean())),
    }


def _direction_analysis(
    tables: Any,
    windows: pl.DataFrame,
    config: dict[str, Any],
    source_system: str,
    target_system: str,
    feature_smoke_windows: int | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    seed = int(config["seed"])
    lookback = int(config.get("features", {}).get("lookback_hours", CINC_LOOKBACK_HOURS))
    calibration_fraction = float(config.get("models", {}).get("calibration_fraction", 0.30))
    source_timeseries = tables.timeseries.filter(pl.col("hospitalid") == source_system)
    source_patients = tables.patients.filter(pl.col("hospitalid") == source_system)
    source_windows = windows.filter(pl.col("hospitalid") == source_system)
    target_timeseries = tables.timeseries.filter(pl.col("hospitalid") == target_system)
    target_patients = tables.patients.filter(pl.col("hospitalid") == target_system)
    target_windows = windows.filter(pl.col("hospitalid") == target_system)
    if feature_smoke_windows is not None:
        source_windows = source_windows.head(feature_smoke_windows)
        target_windows = target_windows.head(feature_smoke_windows)

    filler = fit_cinc_gap_filler(source_timeseries, source_patients, seed=seed)
    missing_pool_variables = sorted(
        set(
            [
                column
                for column in source_timeseries.columns
                if column
                not in {
                    "record_id",
                    "hospitalid",
                    "hour",
                    "sepsis_label",
                    "age",
                    "gender",
                    "unit1",
                    "unit2",
                    "hosp_adm_time",
                    "iculos",
                }
            ]
        )
        - set(filler.pools)
    )

    source_tables = build_cinc_feature_tables_vectorised(
        source_timeseries,
        source_windows,
        source_patients,
        filler,
        views=T2_VIEWS,
        lookback_hours=lookback,
    )
    models: dict[str, Any] = {}
    logistic_models: dict[str, Any] = {}
    for view in T2_VIEWS:
        labels = source_tables[view].select("record_id", "prediction_hour", "y_t2")
        models[view] = train_view_model(
            source_tables[view],
            labels,
            view=view,
            label_col="y_t2",
            model_kind="lightgbm",
            seed=seed,
            calibration_fraction=calibration_fraction,
        )
        logistic_models[view] = train_view_model(
            source_tables[view],
            labels,
            view=view,
            label_col="y_t2",
            model_kind="logistic_regression",
            seed=seed,
            calibration_fraction=calibration_fraction,
        )
    labels_f = source_tables["F"].select("record_id", "prediction_hour", "y_t2")
    models["F_seed"] = train_view_model(
        source_tables["F"],
        labels_f,
        view="F",
        label_col="y_t2",
        model_kind="lightgbm",
        seed=seed + 1,
        calibration_fraction=calibration_fraction,
    )
    source_predictions = _predict_frame(source_tables, models)
    atc_threshold, source_apparent_accuracy = _source_atc_threshold(
        source_predictions.select("p_F", "y_t2"), "p_F", "y_t2"
    )
    source_summary = _summarise_predictions(source_predictions)
    source_logistic_predictions = source_predictions.select(
        "record_id", "hospitalid", "prediction_hour", "y_t2"
    ).with_columns(
        [
            pl.Series(
                f"p_{view}",
                logistic_models[view].predict_proba(source_tables[view]),
            )
            for view in T2_VIEWS
        ]
    )
    source_logistic_summary = _summarise_predictions(
        source_logistic_predictions, model_kind="logistic_regression"
    )
    del source_tables, source_predictions, source_logistic_predictions

    target_tables = build_cinc_feature_tables_vectorised(
        target_timeseries,
        target_windows,
        target_patients,
        filler,
        views=T2_VIEWS,
        lookback_hours=lookback,
    )
    target_predictions = _predict_frame(target_tables, models)
    target_summary = _summarise_predictions(target_predictions)
    target_logistic_predictions = target_predictions.select(
        "record_id", "hospitalid", "prediction_hour", "y_t2"
    ).with_columns(
        [
            pl.Series(
                f"p_{view}",
                logistic_models[view].predict_proba(target_tables[view]),
            )
            for view in T2_VIEWS
        ]
    )
    target_logistic_summary = _summarise_predictions(
        target_logistic_predictions, model_kind="logistic_regression"
    )
    record_signals = _record_signal_correlations(target_predictions, atc_threshold)
    baseline_pc = target_predictions.select(
        "record_id", "prediction_hour", "p_C"
    )
    baseline_rmse = float(target_summary["F"]["rmse"])
    baseline_cpd = float(target_summary["F"]["cpd_rms"])
    del target_tables

    rows: list[dict[str, Any]] = []
    base_row_common = {
        "source_system": source_system,
        "target_system": target_system,
        "n_patients": target_summary["n_patients"],
        "n_windows": target_summary["n_windows"],
    }
    for view in T2_VIEWS:
        rows.append(
            {
                **base_row_common,
                "condition": "baseline",
                "family": "baseline",
                "strength": 0.0,
                "view": view,
                "model_kind": "lightgbm",
                "auroc": target_summary[view]["auroc"],
                "brier": target_summary[view]["brier"],
                "rmse": target_summary[view]["rmse"],
                "oe_ratio": target_summary[view]["oe_ratio"],
                "cpd_rms": target_summary[view].get("cpd_rms"),
            }
        )
        rows.append(
            {
                **base_row_common,
                "condition": "baseline",
                "family": "baseline",
                "strength": 0.0,
                "view": view,
                "model_kind": "logistic_regression",
                "auroc": target_logistic_summary[view]["auroc"],
                "brier": target_logistic_summary[view]["brier"],
                "rmse": target_logistic_summary[view]["rmse"],
                "oe_ratio": target_logistic_summary[view]["oe_ratio"],
                "cpd_rms": target_logistic_summary[view].get("cpd_rms"),
            }
        )

    shift_results: list[dict[str, Any]] = []
    for family in SHIFT_FAMILIES:
        family_rows: list[dict[str, Any]] = [
            {
                "family": family,
                "strength": 0.0,
                "auroc": target_summary["F"]["auroc"],
                "brier": target_summary["F"]["brier"],
                "rmse": target_summary["F"]["rmse"],
                "cpd_rms": target_summary["F"]["cpd_rms"],
                "delta_rmse": 0.0,
                "delta_cpd": 0.0,
            }
        ]
        for index, strength in enumerate(SHIFT_STRENGTHS):
            shift_seed = seed + 1000 + 37 * index
            shifted_timeseries = apply_cinc_shift(
                target_timeseries,
                {target_system: float(strength)},
                family=family,
                seed=shift_seed,
            )
            shifted_tables = build_cinc_feature_tables_vectorised(
                shifted_timeseries,
                target_windows,
                target_patients,
                filler,
                views=("V", "F"),
                lookback_hours=lookback,
            )
            p_v = models["V"].predict_proba(shifted_tables["V"])
            p_f = models["F"].predict_proba(shifted_tables["F"])
            shifted_predictions = (
                target_predictions.select(
                    "record_id", "hospitalid", "prediction_hour", "y_t2"
                )
                .join(baseline_pc, on=["record_id", "prediction_hour"], how="left")
                .sort(["record_id", "prediction_hour"])
                .with_columns(
                    pl.Series("p_V", p_v),
                    pl.Series("p_F", p_f),
                )
            )
            y = shifted_predictions["y_t2"].cast(pl.Float64).to_numpy()
            ids = shifted_predictions["record_id"].to_numpy()
            p_c = shifted_predictions["p_C"].to_numpy()
            p_full = shifted_predictions["p_F"].to_numpy()
            metrics = _prediction_metrics(y, p_full, ids)
            metrics_v = _prediction_metrics(
                y, shifted_predictions["p_V"].to_numpy(), ids
            )
            cpd = clinical_practice_disagreement(p_full, p_c, patient_ids=ids)
            row = {
                "source_system": source_system,
                "target_system": target_system,
                "n_patients": target_summary["n_patients"],
                "n_windows": target_summary["n_windows"],
                "condition": "shift",
                "family": family,
                "strength": float(strength),
                "view": "F",
                "model_kind": "lightgbm",
                "auroc": metrics["auroc"],
                "brier": metrics["brier"],
                "rmse": metrics["rmse"],
                "oe_ratio": metrics["oe_ratio"],
                "cpd_rms": _jsonable(cpd.rms),
                "cpd_rank_disagreement": _jsonable(cpd.rank_disagreement),
                "cpd_jaccard_top10": _jsonable(cpd.jaccard_top10),
                "v_auroc": metrics_v["auroc"],
                "v_rmse": metrics_v["rmse"],
            }
            rows.append(row)
            family_rows.append(
                {
                    "family": family,
                    "strength": float(strength),
                    "auroc": metrics["auroc"],
                    "brier": metrics["brier"],
                    "rmse": metrics["rmse"],
                    "cpd_rms": _jsonable(cpd.rms),
                    "delta_rmse": _jsonable(float(metrics["rmse"]) - baseline_rmse),
                    "delta_cpd": _jsonable(float(cpd.rms) - baseline_cpd),
                }
            )
            shift_results.append(row)
            del shifted_tables, shifted_predictions

        strengths_arr = np.asarray([r["strength"] for r in family_rows], dtype=float)
        cpd_arr = np.asarray([float(r["cpd_rms"]) for r in family_rows], dtype=float)
        rmse_arr = np.asarray([float(r["rmse"]) for r in family_rows], dtype=float)
        delta_cpd = np.asarray([float(r["delta_cpd"]) for r in family_rows], dtype=float)
        delta_rmse = np.asarray([float(r["delta_rmse"]) for r in family_rows], dtype=float)
        target_summary.setdefault("shift_dose_response", {})[family] = {
            "strengths": [float(v) for v in SHIFT_STRENGTHS],
            "spearman_strength_cpd": _jsonable(spearman_correlation(strengths_arr, cpd_arr)),
            "spearman_strength_rmse": _jsonable(spearman_correlation(strengths_arr, rmse_arr)),
            "spearman_delta_cpd_delta_rmse": _jsonable(
                spearman_correlation(delta_cpd, delta_rmse)
            ),
            "rows": family_rows,
        }
    del target_predictions, target_logistic_predictions

    direction_summary = {
        "source_system": source_system,
        "target_system": target_system,
        "n_source_records": int(source_patients.height),
        "n_target_records": int(target_patients.height),
        "n_source_windows": int(source_windows.height),
        "n_target_windows": int(target_windows.height),
        "source_apparent": source_summary,
        "source_logistic": source_logistic_summary,
        "target": target_summary,
        "target_logistic": target_logistic_summary,
        "record_signal_correlations": record_signals,
        "atc_threshold": _jsonable(atc_threshold),
        "source_apparent_accuracy": _jsonable(source_apparent_accuracy),
        "missing_source_pool_variables": missing_pool_variables,
    }
    return direction_summary, rows


def run_t2_cross_system(
    raw_dir: str | Path,
    config: dict[str, Any],
    feature_smoke_windows: int | None = None,
) -> dict[str, Any]:
    """Run T2 cross-system evaluation for A->B and B->A."""
    data_cfg = config["data"]
    systems = [str(s).upper() for s in data_cfg.get("systems", ["A", "B"])]
    if len(systems) != 2:
        raise ValueError("T2 cross-system evaluation expects exactly two systems")
    tables = load_cinc2019_tables(raw_dir, systems=tuple(systems))
    windows = build_cinc_windows(
        tables.timeseries, min_hour=int(data_cfg.get("min_hour", 6))
    )
    directions = [(systems[0], systems[1]), (systems[1], systems[0])]
    summaries: dict[str, Any] = {}
    all_rows: list[dict[str, Any]] = []
    for source_system, target_system in directions:
        key = f"{source_system}_to_{target_system}"
        summary, rows = _direction_analysis(
            tables,
            windows,
            config,
            source_system,
            target_system,
            feature_smoke_windows=feature_smoke_windows,
        )
        summaries[key] = summary
        all_rows.extend(rows)
    payload = {
        "stage": "T2_cross_system",
        "dataset": "cinc2019",
        "open_data_only": True,
        "two_systems_only": True,
        "no_population_guarantee": True,
        "n_systems": 2,
        "n_records": int(tables.patients.height),
        "n_windows": int(windows.height),
        "n_sepsis_events": int(windows.filter(pl.col("y_t2") == 1).height),
        "lookback_hours": int(
            config.get("features", {}).get("lookback_hours", CINC_LOOKBACK_HOURS)
        ),
        "seed": int(config["seed"]),
        "torch_available": False,
        "gru_status": "not_run_torch_not_installed",
        "directions": summaries,
    }
    return {"metadata": payload, "rows": all_rows}


def write_outputs(payload: dict[str, Any], export_dir: str | Path) -> Path:
    output_dir = Path(export_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "cinc2019_cross_system.json"
    export_aggregates_json(
        payload["rows"],
        path,
        metadata=payload["metadata"],
    )
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/cinc2019.yaml")
    parser.add_argument("--raw-dir", default=None)
    parser.add_argument("--export-aggregates", default="results/agg")
    parser.add_argument("--smoke-windows", type=int, default=None)
    args = parser.parse_args(argv)
    config = load_config(args.config)
    raw_dir = args.raw_dir or config["data"].get("raw_dir", "data/raw/cinc2019")
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="The covariance matrix associated to your dataset is not full rank",
            category=UserWarning,
        )
        payload = run_t2_cross_system(
            raw_dir, config, feature_smoke_windows=args.smoke_windows
        )
    path = write_outputs(payload, args.export_aggregates)
    print(f"Wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
