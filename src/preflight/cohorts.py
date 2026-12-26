"""Cohort definitions and label-free hospital eligibility.

Two open-data tasks (OSF j254u):

* **T1 (SIVEP-Gripe, primary).** Adults hospitalised with severe acute
  respiratory illness, admitted 2022-01-01 to 2023-12-31, predict in-hospital
  death versus cure at admission among records with a known outcome. Hospital
  eligibility is label-free: >=300 eligible hospitalisations in the window and
  a populated hospital identifier. If G1 fails, widen to 2021-2023 with
  calendar quarter as a case-mix variable, then lower eligibility to >=200.
* **T2 (CinC 2019, secondary).** Hourly prediction rows at hours >=6 using the
  provided ``SepsisLabel``.
"""

from __future__ import annotations

import datetime as _dt
from typing import Any

import polars as pl

MIN_AGE_YEARS = 18


# ---------------------------------------------------------------------------
# SIVEP-Gripe T1 cohort and label-free hospital eligibility
# ---------------------------------------------------------------------------

SIVEP_WINDOW_START = "2022-01-01"
SIVEP_WINDOW_END = "2023-12-31"
SIVEP_WIDE_WINDOW_START = "2021-01-01"
SIVEP_WIDE_WINDOW_END = "2023-12-31"
MIN_ELIGIBLE_HOSPITALISATIONS = 300
FALLBACK_MIN_ELIGIBLE_HOSPITALISATIONS = 200
G1_MIN_ELIGIBLE_HOSPITALS = 100


def _date_literal(value: str | Any) -> pl.Expr:
    if isinstance(value, str):
        parsed = _dt.date.fromisoformat(value)
    elif isinstance(value, _dt.datetime):
        parsed = value.date()
    else:
        parsed = value
    return pl.lit(parsed, dtype=pl.Date)


def build_sivep_cohort(
    records: pl.DataFrame,
    start_date: str = SIVEP_WINDOW_START,
    end_date: str = SIVEP_WINDOW_END,
    min_age_years: float = MIN_AGE_YEARS,
    require_known_outcome: bool = False,
) -> pl.DataFrame:
    """Apply the T1 admission window, adult and populated-identifier rules.

    Eligibility counts are label-free, so by default records with an unknown
    outcome are kept (``outcome_known`` flags them). Use
    ``require_known_outcome=True`` for the labelled modelling cohort.
    """
    if records.is_empty():
        return records
    required = {"record_id", "hospital_id", "admission_date", "age_years"}
    missing = sorted(required - set(records.columns))
    if missing:
        raise ValueError(f"SIVEP records missing columns: {missing}")
    filtered = records.filter(
        pl.col("hospital_id").is_not_null()
        & (pl.col("hospital_id") != "")
        & pl.col("admission_date").is_not_null()
        & (pl.col("admission_date") >= _date_literal(start_date))
        & (pl.col("admission_date") <= _date_literal(end_date))
        & (pl.col("age_years") >= float(min_age_years))
    )
    if require_known_outcome:
        filtered = filtered.filter(pl.col("outcome_known"))
    if filtered.is_empty():
        return filtered
    quarter = (
        pl.col("admission_date").dt.year().cast(pl.String)
        + "Q"
        + pl.col("admission_date").dt.quarter().cast(pl.String)
    )
    quarter_index = (
        (pl.col("admission_date").dt.year() - 2021) * 4
        + pl.col("admission_date").dt.quarter()
    )
    return filtered.with_columns(
        quarter.alias("quarter"),
        quarter_index.cast(pl.Int64).alias("quarter_index"),
    ).sort("record_id")


def assess_sivep_eligibility(
    cohort: pl.DataFrame,
    min_hospitalisations: int = MIN_ELIGIBLE_HOSPITALISATIONS,
) -> pl.DataFrame:
    """Label-free target-hospital eligibility: >=N hospitalisations and an id.

    No outcome labels or event counts enter this rule.
    """
    if min_hospitalisations < 1:
        raise ValueError("min_hospitalisations must be positive")
    if cohort.is_empty():
        return pl.DataFrame(
            schema={
                "hospitalid": pl.String,
                "n_hospitalisations": pl.Int64,
                "eligible": pl.Boolean,
            }
        )
    counts = (
        cohort.filter(pl.col("hospital_id").is_not_null() & (pl.col("hospital_id") != ""))
        .group_by("hospital_id")
        .agg(pl.len().cast(pl.Int64).alias("n_hospitalisations"))
        .rename({"hospital_id": "hospitalid"})
        .with_columns(
            (pl.col("n_hospitalisations") >= int(min_hospitalisations)).alias("eligible")
        )
        .sort("hospitalid")
    )
    return counts.select("hospitalid", "n_hospitalisations", "eligible")


def resolve_sivep_g1(
    records: pl.DataFrame,
    min_hospitalisations: int = MIN_ELIGIBLE_HOSPITALISATIONS,
    min_hospitals: int = G1_MIN_ELIGIBLE_HOSPITALS,
    fallback_min_hospitalisations: int = FALLBACK_MIN_ELIGIBLE_HOSPITALISATIONS,
) -> dict[str, object]:
    """Run G1 with the pre-registered fallback order.

    1. 2022-2023 window, threshold 300;
    2. if G1 fails, widen to 2021-2023 (calendar quarter kept as a case-mix
       variable), threshold 300;
    3. if still failing, lower the threshold to 200.
    """
    steps: list[dict[str, object]] = []
    attempts = [
        ("primary_2022_2023", SIVEP_WINDOW_START, SIVEP_WINDOW_END, min_hospitalisations),
        ("widened_2021_2023", SIVEP_WIDE_WINDOW_START, SIVEP_WIDE_WINDOW_END, min_hospitalisations),
        (
            "lowered_threshold_200",
            SIVEP_WIDE_WINDOW_START,
            SIVEP_WIDE_WINDOW_END,
            fallback_min_hospitalisations,
        ),
    ]
    chosen: dict[str, object] | None = None
    for label, start, end, threshold in attempts:
        cohort = build_sivep_cohort(records, start_date=start, end_date=end)
        eligibility = assess_sivep_eligibility(cohort, min_hospitalisations=threshold)
        n_eligible = int(eligibility.filter(pl.col("eligible")).height)
        step = {
            "step": label,
            "start_date": start,
            "end_date": end,
            "min_hospitalisations": int(threshold),
            "n_cohort_hospitalisations": int(cohort.height),
            "n_eligible_hospitals": n_eligible,
            "passed": n_eligible >= int(min_hospitals),
            "eligibility": eligibility,
            "cohort": cohort,
        }
        steps.append(step)
        if n_eligible >= int(min_hospitals):
            chosen = step
            break
    final = chosen if chosen is not None else steps[-1]
    return {
        "passed": bool(final["passed"]),
        "n_eligible_hospitals": int(final["n_eligible_hospitals"]),
        "window": (final["start_date"], final["end_date"]),
        "min_hospitalisations": int(final["min_hospitalisations"]),
        "fallback_steps": [str(step["step"]) for step in steps[1:]],
        "eligibility": final["eligibility"],
        "cohort": final["cohort"],
        "steps": [
            {key: value for key, value in step.items() if key not in ("eligibility", "cohort")}
            for step in steps
        ],
    }


# ---------------------------------------------------------------------------
# CinC 2019 T2 prediction rows
# ---------------------------------------------------------------------------

CINC_MIN_PREDICTION_HOUR = 6


def build_cinc_windows(
    timeseries: pl.DataFrame,
    min_hour: int = CINC_MIN_PREDICTION_HOUR,
) -> pl.DataFrame:
    """Prediction rows at hours >=6 with the provided hourly SepsisLabel."""
    required = {"record_id", "hospitalid", "hour", "sepsis_label"}
    missing = sorted(required - set(timeseries.columns))
    if missing:
        raise ValueError(f"CinC timeseries missing columns: {missing}")
    if min_hour < 1:
        raise ValueError("min_hour must be at least 1")
    rows = (
        timeseries.filter(
            (pl.col("hour") >= int(min_hour))
            & pl.col("sepsis_label").is_not_null()
            & pl.col("sepsis_label").is_in([0, 1])
        )
        .select(
            pl.col("record_id").cast(pl.Int64),
            pl.col("hospitalid").cast(pl.String),
            pl.col("hour").cast(pl.Int64).alias("prediction_hour"),
            pl.col("sepsis_label").cast(pl.Int64).alias("y_t2"),
        )
        .sort(["record_id", "prediction_hour"])
    )
    return rows


# ---------------------------------------------------------------------------
# Phase 3 design D1 (task T3): 48 h landmark on SIVEP
# ---------------------------------------------------------------------------

# SIVEP dates have day resolution and no admission hour. A field dated on or
# before admission + 1 day lies within 48 h of admission whatever the hour; an
# outcome dated admission + 3 days or later lies more than 48 h after it.
# Day 2 is ambiguous on both sides, so it is neither an input nor a cohort day.
LANDMARK_LAST_INPUT_DAY = 1
LANDMARK_FIRST_OUTCOME_DAY = 3


def build_sivep_landmark_cohort(cohort: pl.DataFrame) -> pl.DataFrame:
    """T3 cohort: known outcome, still admitted (alive) at the 48 h landmark.

    Keeps records whose outcome date (``DT_EVOLUCA``) is at least
    ``LANDMARK_FIRST_OUTCOME_DAY`` days after admission. The rule is the same
    for cure and death, so it does not select on the label.
    """
    days = (pl.col("outcome_date") - pl.col("admission_date")).dt.total_days()
    return cohort.filter(
        pl.col("outcome_known")
        & pl.col("outcome_date").is_not_null()
        & (days >= LANDMARK_FIRST_OUTCOME_DAY)
    )
