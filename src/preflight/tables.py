"""Supplementary cohort characteristics tables for the SIVEP-Gripe study.

Builds two descriptive tables from open data and existing aggregate exports:

* Table S1: patient/hospital characteristics by analysis role (training pool,
  development, confirmatory), using the same role split as the Study 1 analysis;
* Table S2: comparison of hospital-level characteristics and performance
  between development and confirmatory hospitals.

Table S3 (key-subgroup certificate intervals) is produced by
``preflight.subgroups``.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from preflight.adapters import (
    SIVEP_COMORBIDITY_FIELDS,
    load_sivep_tables,
    sivep_gate_g0,
)
from preflight.cohorts import resolve_sivep_g1
from preflight.config import load_config
from preflight.splits import assign_development_split

COMMON_HOSPITAL_COLUMNS: tuple[str, ...] = (
    "n_patients",
    "n_events",
    "case_mix_age",
    "case_mix_sex_male",
    "case_mix_comorbidity_burden",
    "mean_p_variance",
    "e_F",
    "e_C",
    "brier_F",
    "brier_C",
    "auroc_F",
    "auroc_C",
    "oe_F",
    "cpd_rms",
    "cpd_rank_disagreement",
    "cpd_jaccard_top10",
)
COUNT_COLUMNS: tuple[str, ...] = ("n_patients", "n_events")


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _median_iqr(values: np.ndarray) -> dict[str, Any]:
    array = np.asarray(values, dtype=float)
    array = array[np.isfinite(array)]
    if array.size == 0:
        return {"n": 0, "median": None, "q1": None, "q3": None}
    return {
        "n": int(array.size),
        "median": float(np.median(array)),
        "q1": float(np.percentile(array, 25)),
        "q3": float(np.percentile(array, 75)),
    }


def _mean_sd(values: np.ndarray) -> dict[str, Any]:
    array = np.asarray(values, dtype=float)
    array = array[np.isfinite(array)]
    if array.size == 0:
        return {"n": 0, "mean": None, "sd": None}
    return {
        "n": int(array.size),
        "mean": float(array.mean()),
        "sd": float(array.std(ddof=1)) if array.size > 1 else None,
    }


def _count_pct(mask: np.ndarray) -> dict[str, Any]:
    array = np.asarray(mask, dtype=bool)
    return {
        "n": int(array.sum()),
        "total": int(array.size),
        "percent": float(100.0 * array.mean()) if array.size else None,
    }


def _role_characteristics(records: pl.DataFrame) -> dict[str, Any]:
    comorbidity_cols = [c for c in SIVEP_COMORBIDITY_FIELDS if c in records.columns]
    comorbidity_exprs = [
        pl.col(c).cast(pl.Float64, strict=False) for c in comorbidity_cols
    ]
    known_comorbidity = pl.max_horizontal(
        [expr.is_not_null().cast(pl.Int8) for expr in comorbidity_exprs]
    ) if comorbidity_exprs else pl.lit(0)
    any_comorbidity = pl.max_horizontal(
        [(expr == 1.0).fill_null(False).cast(pl.Int8) for expr in comorbidity_exprs]
    ) if comorbidity_exprs else pl.lit(0)
    comorbidity_count = pl.sum_horizontal(
        [(expr == 1.0).fill_null(False).cast(pl.Float64) for expr in comorbidity_exprs]
    ) if comorbidity_exprs else pl.lit(0.0)
    delay = (pl.col("admission_date") - pl.col("onset_date")).dt.total_days()
    frame = records.with_columns(
        known_comorbidity.alias("_known_comorb"),
        any_comorbidity.alias("_any_comorb"),
        comorbidity_count.alias("_comorb_count"),
        pl.when(delay >= 0).then(delay.cast(pl.Float64)).otherwise(None).alias("_delay"),
    )
    age = frame["age_years"].cast(pl.Float64, strict=False).to_numpy()
    sex = frame["sex_male"].cast(pl.Float64, strict=False).to_numpy()
    known = frame["_known_comorb"].to_numpy().astype(bool)
    any_comorb = frame["_any_comorb"].to_numpy().astype(bool)
    comorb_count = frame["_comorb_count"].to_numpy().astype(float)
    delay_values = frame["_delay"].cast(pl.Float64, strict=False).to_numpy()
    deaths = frame["y_t1"].cast(pl.Float64, strict=False).to_numpy()
    sizes = (
        frame.group_by("hospital_id")
        .len()
        .sort("hospital_id")["len"]
        .to_numpy()
        .astype(float)
    )
    sex_known = np.isfinite(sex)
    return {
        "n_hospitals": int(frame["hospital_id"].n_unique()),
        "n_hospitalisations": int(frame.height),
        "n_deaths": int(np.nansum(deaths == 1.0)),
        "deaths": _count_pct(np.nan_to_num(deaths, nan=0.0) == 1.0),
        "age_years": _median_iqr(age),
        "age_missing": _count_pct(~np.isfinite(age)),
        "sex_male": _count_pct(np.nan_to_num(sex, nan=0.0) == 1.0),
        "sex_missing": _count_pct(~sex_known),
        "any_comorbidity_among_known": _count_pct(any_comorb[known]),
        "comorbidity_flags_known": _count_pct(known),
        "comorbidity_count_per_hospitalisation": _mean_sd(comorb_count),
        "onset_to_admission_days": _median_iqr(delay_values),
        "onset_delay_missing": _count_pct(~np.isfinite(delay_values)),
        "hospital_size_patients": _median_iqr(sizes),
    }


def build_characteristics_tables(
    raw_dir: str | Path,
    config: dict[str, Any],
    dictionary_path: str | Path | None = None,
    development_path: str | Path = "results/agg/sivep_development.json",
    confirmatory_path: str | Path = "results/agg/sivep_confirmatory.json",
) -> dict[str, Any]:
    data_cfg = config["data"]
    eligibility_cfg = config["eligibility"]
    split_cfg = config["splits"]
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
        raise ValueError(f"Gate G0 failed: {g0}")
    g1 = resolve_sivep_g1(
        tables.records,
        min_hospitalisations=int(eligibility_cfg.get("min_hospitalisations", 300)),
        min_hospitals=int(eligibility_cfg.get("min_hospitals_g1", 100)),
        fallback_min_hospitalisations=int(
            eligibility_cfg.get("fallback_min_hospitalisations", 200)
        ),
    )
    if not g1["passed"]:
        raise ValueError("Gate G1 failed")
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
    training_ids = set(hospital_ids) - confirmatory_ids
    roles = {
        "training_pool": cohort.filter(pl.col("hospital_id").is_in(sorted(training_ids))),
        "development": cohort.filter(pl.col("hospital_id").is_in(sorted(development_ids))),
        "confirmatory": cohort.filter(pl.col("hospital_id").is_in(sorted(confirmatory_ids))),
    }
    table_s1 = {name: _role_characteristics(frame) for name, frame in roles.items()}

    development_rows = pl.DataFrame(
        json.loads(Path(development_path).read_text(encoding="utf-8"))["rows"]
    )
    confirmatory_rows = pl.DataFrame(
        json.loads(Path(confirmatory_path).read_text(encoding="utf-8"))["rows"]
    )
    table_s2: dict[str, Any] = {}
    for column in COMMON_HOSPITAL_COLUMNS:
        if column not in development_rows.columns or column not in confirmatory_rows.columns:
            continue
        dev_values = development_rows[column].cast(pl.Float64, strict=False).to_numpy()
        conf_values = confirmatory_rows[column].cast(pl.Float64, strict=False).to_numpy()
        table_s2[column] = {
            "development": {
                "median_iqr": _median_iqr(dev_values),
                "mean_sd": _mean_sd(dev_values),
            },
            "confirmatory": {
                "median_iqr": _median_iqr(conf_values),
                "mean_sd": _mean_sd(conf_values),
            },
        }
    return {
        "schema": "preflight-supplementary-tables-v1",
        "metadata": {
            "dataset": "sivep",
            "stage": "M7_supplementary_tables",
            "preregistration_id": "j254u",
            "g1_window": [window_start, window_end],
            "n_training_pool_hospitals": table_s1["training_pool"]["n_hospitals"],
            "n_development_hospitals": table_s1["development"]["n_hospitals"],
            "n_confirmatory_hospitals": table_s1["confirmatory"]["n_hospitals"],
            "note": (
                "Descriptive tables from the open SIVEP-Gripe cohort and existing "
                "aggregate exports; no new hypothesis test."
            ),
        },
        "table_s1_cohort_characteristics": table_s1,
        "table_s2_hospital_comparison": table_s2,
    }


def write_tables_output(payload: dict[str, Any], export_dir: str | Path) -> Path:
    output_dir = Path(export_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "sivep_tables.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return path


def _fmt_median_iqr(value: Any) -> str:
    if not value or value.get("median") is None:
        return "—"
    return f"{value['median']:.3f} ({value['q1']:.3f}–{value['q3']:.3f})"


def _fmt_mean_sd(value: Any) -> str:
    if not value or value.get("mean") is None:
        return "—"
    sd = value.get("sd")
    return f"{value['mean']:.3f} (SD {sd:.3f})" if sd is not None else f"{value['mean']:.3f}"


def _fmt_count_pct(value: Any) -> str:
    if not value or value.get("percent") is None:
        return "—"
    return f"{value['n']:,} ({value['percent']:.1f}%)"


def write_supplementary_markdown(
    tables_payload: dict[str, Any],
    subgroups_payload: dict[str, Any] | None,
    path: str | Path,
) -> Path:
    """Render the aggregate JSON tables into a manuscript-ready markdown file."""
    s1 = tables_payload["table_s1_cohort_characteristics"]
    s2 = tables_payload["table_s2_hospital_comparison"]
    roles = (
        ("training_pool", "Training pool"),
        ("development", "Development"),
        ("confirmatory", "Confirmatory"),
    )
    lines = [
        "# PreFlight supplementary tables",
        "",
        "All values are computed from open SIVEP-Gripe SRAG 2021–2023 data and the",
        "aggregate exports in `results/agg/`; no new hypothesis test is reported here.",
        "",
        "## Table S1. Cohort characteristics by analysis role",
        "",
        "The training pool includes non-eligible hospitals plus the development hospitals,",
        "matching the source pool used by the M6 confirmatory analysis. Counts with",
        "percentages use all hospitalisations in the role; age and onset-to-admission",
        "delay are median (IQR) in years and days. Comorbidity count is the mean number",
        "of recorded positive comorbidity flags per hospitalisation (of 11 flags).",
        "",
        "| Characteristic | " + " | ".join(label for _, label in roles) + " |",
        "|---|---:|---:|---:|",
    ]
    s1_rows = (
        ("Hospitals, n", lambda x: f"{x['n_hospitals']:,}"),
        ("Hospitalisations, n", lambda x: f"{x['n_hospitalisations']:,}"),
        ("Deaths, n (%)", lambda x: _fmt_count_pct(x["deaths"])),
        ("Age, years, median (IQR)", lambda x: _fmt_median_iqr(x["age_years"])),
        ("Age missing, n (%)", lambda x: _fmt_count_pct(x["age_missing"])),
        ("Male, n (%)", lambda x: _fmt_count_pct(x["sex_male"])),
        ("Sex missing, n (%)", lambda x: _fmt_count_pct(x["sex_missing"])),
        (
            "Any comorbidity among known, n (%)",
            lambda x: _fmt_count_pct(x["any_comorbidity_among_known"]),
        ),
        (
            "Comorbidity flags known, n (%)",
            lambda x: _fmt_count_pct(x["comorbidity_flags_known"]),
        ),
        (
            "Comorbidity count, mean (SD)",
            lambda x: _fmt_mean_sd(x["comorbidity_count_per_hospitalisation"]),
        ),
        (
            "Onset-to-admission, days, median (IQR)",
            lambda x: _fmt_median_iqr(x["onset_to_admission_days"]),
        ),
        (
            "Onset delay missing, n (%)",
            lambda x: _fmt_count_pct(x["onset_delay_missing"]),
        ),
        (
            "Hospital size, patients, median (IQR)",
            lambda x: _fmt_median_iqr(x["hospital_size_patients"]),
        ),
    )
    for label, extractor in s1_rows:
        lines.append(
            f"| {label} | " + " | ".join(extractor(s1[key]) for key, _ in roles) + " |"
        )

    lines.extend(
        [
            "",
            "## Table S2. Hospital-level comparison: development versus confirmatory",
            "",
            "Values are per-hospital summaries; counts use median (IQR) and other",
            "measures use mean (SD). Development rows are from `sivep_development.json`",
            "and confirmatory rows from `sivep_confirmatory.json`.",
            "",
            "| Hospital-level measure | Development | Confirmatory |",
            "|---|---:|---:|",
        ]
    )
    for column, value in s2.items():
        if column in COUNT_COLUMNS:
            left = _fmt_median_iqr(value["development"]["median_iqr"])
            right = _fmt_median_iqr(value["confirmatory"]["median_iqr"])
        else:
            left = _fmt_mean_sd(value["development"]["mean_sd"])
            right = _fmt_mean_sd(value["confirmatory"]["mean_sd"])
        lines.append(f"| {column} | {left} | {right} |")

    if subgroups_payload is not None:
        cutpoints = subgroups_payload["metadata"]["dimensions"]
        lines.extend(
            [
                "",
                "## Table S3. Key-subgroup certificate intervals (exploratory)",
                "",
                "Subgroups are fixed tertiles of label-free hospital features; intervals",
                "are 2.5th–97.5th percentiles over 1,000 hospital-bootstrap replicates",
                "cycled across the 200 preregistered re-splits. Cut points: hospital size",
                f"{[round(v, 1) for v in cutpoints['hospital_size']['cut_points']]}, mean",
                "case-mix age "
                f"{[round(v, 1) for v in cutpoints['case_mix_age']['cut_points']]}, and",
                "clinical documentation completeness "
                f"{[round(v, 3) for v in cutpoints['documentation_completeness']['cut_points']]}.",
                "",
                "| Dimension | Tertile | Method | Hospitals | "
                "Coverage mean (95% interval) | Mean slack (95% interval) |",
                "|---|---|---|---:|---:|---:|",
            ]
        )
        for row in subgroups_payload["rows"]:
            coverage = row["coverage"]
            slack = row["mean_slack"]
            coverage_text = (
                f"{coverage['mean']:.4f} ({coverage['ci_low']:.4f}–{coverage['ci_high']:.4f})"
                if coverage.get("mean") is not None
                else "—"
            )
            slack_text = (
                f"{slack['mean']:.4f} ({slack['ci_low']:.4f}–{slack['ci_high']:.4f})"
                if slack.get("mean") is not None
                else "—"
            )
            lines.append(
                f"| {row['dimension']} | {row['level']} | {row['method']} | "
                f"{row['n_hospitals_total']} | {coverage_text} | {slack_text} |"
            )

    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/sivep.yaml")
    parser.add_argument("--raw-dir", default=None)
    parser.add_argument("--export-aggregates", default="results/agg")
    parser.add_argument("--development", default="results/agg/sivep_development.json")
    parser.add_argument("--confirmatory", default="results/agg/sivep_confirmatory.json")
    parser.add_argument("--subgroups", default="results/agg/sivep_subgroups.json")
    parser.add_argument("--markdown", default="paper/supplementary_tables.md")
    args = parser.parse_args(argv)
    config = load_config(args.config)
    raw_dir = args.raw_dir or config["data"].get("raw_dir", "data/raw/sivep")
    payload = build_characteristics_tables(
        raw_dir,
        config,
        development_path=args.development,
        confirmatory_path=args.confirmatory,
    )
    path = write_tables_output(payload, args.export_aggregates)
    print(f"Wrote {path}")
    subgroups_path = Path(args.subgroups)
    subgroups = (
        json.loads(subgroups_path.read_text(encoding="utf-8"))
        if subgroups_path.exists()
        else None
    )
    markdown_path = write_supplementary_markdown(payload, subgroups, args.markdown)
    print(f"Wrote {markdown_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
