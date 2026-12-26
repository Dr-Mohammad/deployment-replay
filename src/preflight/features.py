"""Feature views P (physiology), V (values) and F (full).

P and V are blind to sampling frequency:

1. measurements are binned into hourly intervals aligned to the prediction
   time (bin k covers (k, k+1], with time 0 in bin 0);
2. within each hourly bin the median is taken;
3. missing hourly bins are filled with seeded random draws from the source
   training distribution, never a constant;
4. only last, mean and slope are used, with no missing flags.

F adds care-process features (raw counts, median intervals, time since last,
missing flags, treatment and infusion counts).
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import polars as pl

from preflight.adapters import (
    CINC_CLINICAL_SERIES,
    CINC_LAB_SERIES,
    SIVEP_CLINICAL_FIELDS,
    SIVEP_COMORBIDITY_FIELDS,
    SIVEP_SYMPTOM_FIELDS,
)

PHYSIOLOGY_SERIES: tuple[str, ...] = ("hr", "sbp", "dbp", "map", "rr", "spo2")

LAB_VARIABLES: tuple[str, ...] = (
    "creatinine",
    "lactate",
    "wbc",
    "hemoglobin",
    "platelets",
    "sodium",
    "potassium",
    "bun",
    "bilirubin",
    "glucose",
    "ph",
    "pao2",
    "paco2",
)
SERIES_VARIABLES: tuple[str, ...] = PHYSIOLOGY_SERIES + LAB_VARIABLES
SUMMARY_STATISTICS: tuple[str, ...] = ("last", "mean", "slope")

_HOURLY_SCHEMA = {
    "patientunitstayid": pl.Int64,
    "variable": pl.String,
    "hour_bin": pl.Int64,
    "value": pl.Float64,
}
_RAW_LONG_SCHEMA = {
    "patientunitstayid": pl.Int64,
    "variable": pl.String,
    "available_hours": pl.Float64,
    "hour_bin": pl.Int64,
    "value": pl.Float64,
}


def sex_to_male(value: Any) -> float | None:
    """Map a sex value to 1 (male), 0 (female), or None if unknown."""
    if value is None:
        return None
    if isinstance(value, (int, np.integer)):
        return 1.0 if int(value) == 1 else 0.0
    if isinstance(value, (float, np.floating)):
        if not np.isfinite(value):
            return None
        return 1.0 if float(value) == 1.0 else 0.0
    text = str(value).strip().lower()
    if text in {"m", "male", "1", "true"}:
        return 1.0
    if text in {"f", "female", "0", "false"}:
        return 0.0
    return None


def _measurement_long(
    df: pl.DataFrame, time_col: str, variables: Sequence[str] | None = None
) -> pl.DataFrame:
    if df.is_empty():
        return pl.DataFrame(schema=_RAW_LONG_SCHEMA)
    required = {"patientunitstayid", "variable", time_col, "value"}
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Measurement table missing columns: {missing}")
    work = df.select(
        pl.col("patientunitstayid").cast(pl.Int64).alias("patientunitstayid"),
        pl.col("variable").cast(pl.String).alias("variable"),
        pl.col(time_col).cast(pl.Float64, strict=False).alias("available_hours"),
        pl.col("value").cast(pl.Float64, strict=False).alias("value"),
    )
    if variables is not None:
        work = work.filter(pl.col("variable").is_in(list(variables)))
    work = work.filter(
        pl.col("available_hours").is_not_null()
        & (pl.col("available_hours") >= 0.0)
        & pl.col("value").is_not_null()
        & pl.col("value").is_finite()
    )
    return work.with_columns(
        pl.max_horizontal(
            pl.col("available_hours").ceil().cast(pl.Int64) - 1,
            pl.lit(0, dtype=pl.Int64),
        ).alias("hour_bin")
    ).select(list(_RAW_LONG_SCHEMA))


def _combined_long(
    vitals: pl.DataFrame,
    labs: pl.DataFrame,
    variables: Sequence[str] | None = None,
) -> pl.DataFrame:
    vital_long = _measurement_long(vitals, "time_hours", variables=variables)
    lab_long = _measurement_long(labs, "available_hours", variables=variables)
    if vital_long.is_empty() and lab_long.is_empty():
        return pl.DataFrame(schema=_RAW_LONG_SCHEMA)
    return pl.concat([vital_long, lab_long], how="vertical").sort(
        ["patientunitstayid", "variable", "hour_bin", "available_hours"]
    )


def build_hourly_medians(
    vitals: pl.DataFrame,
    labs: pl.DataFrame,
    variables: Sequence[str] | None = None,
) -> pl.DataFrame:
    """Hourly medians per stay and variable using availability-time bins.

    A lab is available at ``max(labresultoffset, labresultrevisedoffset)``;
    canonical labs expose this as ``available_hours``. Bin ``k`` covers
    ``(k, k+1]`` (with time 0 in bin 0), so bins ``[t-L, ..., t-1]`` are exactly
    the L hours ending at integer prediction time ``t`` and contain no future
    measurements.
    """
    long = _combined_long(vitals, labs, variables=variables)
    if long.is_empty():
        return pl.DataFrame(schema=_HOURLY_SCHEMA)
    return (
        long.group_by(["patientunitstayid", "variable", "hour_bin"])
        .agg(pl.col("value").median().alias("value"))
        .select("patientunitstayid", "variable", "hour_bin", "value")
        .sort(["patientunitstayid", "variable", "hour_bin"])
    )


class SourceGapFiller:
    """Seeded source-distribution gap filler for P/V hourly series."""

    def __init__(
        self,
        pools: Mapping[str, np.ndarray],
        static_pools: Mapping[str, np.ndarray] | None = None,
        seed: int = 20261215,
    ) -> None:
        self.pools: dict[str, np.ndarray] = {
            str(name): np.sort(np.asarray(values, dtype=float).reshape(-1))
            for name, values in pools.items()
            if np.asarray(values).size > 0
        }
        self.static_pools: dict[str, np.ndarray] = {
            str(name): np.sort(np.asarray(values, dtype=float).reshape(-1))
            for name, values in (static_pools or {}).items()
            if np.asarray(values).size > 0
        }
        self.seed = int(seed)

    @classmethod
    def fit(
        cls,
        vitals: pl.DataFrame,
        labs: pl.DataFrame,
        patients: pl.DataFrame | None = None,
        seed: int = 20261215,
        variables: Sequence[str] | None = None,
    ) -> SourceGapFiller:
        """Fit pools from source-training hourly medians and static covariates."""
        hourly = build_hourly_medians(vitals, labs, variables=variables)
        pools: dict[str, np.ndarray] = {}
        if not hourly.is_empty():
            for key, group in hourly.group_by("variable", maintain_order=True):
                values = group["value"].to_numpy().astype(float)
                values = values[np.isfinite(values)]
                if values.size > 0:
                    pools[str(key[0])] = values
        static_pools: dict[str, np.ndarray] = {}
        if patients is not None and not patients.is_empty():
            if "age" in patients.columns:
                ages = (
                    patients["age"]
                    .cast(pl.Float64, strict=False)
                    .fill_null(float("nan"))
                    .to_numpy()
                    .astype(float)
                )
                ages = ages[np.isfinite(ages)]
                if ages.size > 0:
                    static_pools["age"] = ages
            if "sex" in patients.columns:
                sexes = np.asarray(
                    [sex_to_male(v) for v in patients["sex"].to_list()], dtype=float
                )
                sexes = sexes[np.isfinite(sexes)]
                if sexes.size > 0:
                    static_pools["sex_male"] = sexes
        return cls(pools=pools, static_pools=static_pools, seed=seed)

    def has_variable(self, variable: str) -> bool:
        return variable in self.pools

    def _rng(self, stay_id: int, prediction_hour: int, variable_index: int) -> np.random.Generator:
        sequence = np.random.SeedSequence(
            [self.seed, int(stay_id), int(prediction_hour), int(variable_index)]
        )
        return np.random.default_rng(sequence)

    def fill_series(
        self,
        variable: str,
        observed: Mapping[int, float],
        bins: Sequence[int],
        stay_id: int,
        prediction_hour: int,
        variable_index: int,
    ) -> np.ndarray:
        """Fill one variable over ``bins`` with observed medians or source draws."""
        if variable not in self.pools:
            raise KeyError(f"No source training pool for variable {variable!r}")
        if len(bins) == 0:
            raise ValueError("bins must be non-empty")
        pool = self.pools[variable]
        filled = np.empty(len(bins), dtype=float)
        missing_positions: list[int] = []
        for position, hour_bin in enumerate(bins):
            if hour_bin in observed:
                filled[position] = float(observed[hour_bin])
            else:
                missing_positions.append(position)
        if missing_positions:
            rng = self._rng(stay_id, prediction_hour, variable_index)
            draws = rng.choice(pool, size=len(missing_positions), replace=True)
            filled[np.asarray(missing_positions, dtype=int)] = draws.astype(float)
        return filled

    def fill_static(
        self, name: str, value: float | None, stay_id: int, prediction_hour: int
    ) -> float:
        """Use a static covariate or draw a source value when missing."""
        if value is not None and np.isfinite(value):
            return float(value)
        if name not in self.static_pools:
            raise KeyError(f"No source training pool for static covariate {name!r}")
        static_order = {"age": 0, "sex_male": 1}
        index = static_order.get(name, 99)
        sequence = np.random.SeedSequence(
            [self.seed, int(stay_id), int(prediction_hour), 9001, index]
        )
        rng = np.random.default_rng(sequence)
        return float(rng.choice(self.static_pools[name], size=1, replace=True)[0])


# ---------------------------------------------------------------------------
# Generic source-distribution filler (tabular SIVEP C/F views)
# ---------------------------------------------------------------------------


class ColumnDistributionFiller:
    """Seeded source-distribution filler for tabular features.

    Unknown, ignored or missing values are replaced by random draws from the
    source-training empirical distribution of the same column (never a
    constant). The draw is deterministic per ``(key, column index)``.
    """

    def __init__(self, pools: Mapping[str, np.ndarray], seed: int = 20261215) -> None:
        self.pools: dict[str, np.ndarray] = {
            str(name): np.asarray(values, dtype=float).reshape(-1)
            for name, values in pools.items()
            if np.asarray(values).size > 0
        }
        self.seed = int(seed)

    @classmethod
    def fit(
        cls,
        frame: pl.DataFrame,
        columns: Sequence[str],
        seed: int = 20261215,
    ) -> ColumnDistributionFiller:
        pools: dict[str, np.ndarray] = {}
        for column in columns:
            if column not in frame.columns:
                continue
            values = (
                frame[column]
                .cast(pl.Float64, strict=False)
                .fill_null(float("nan"))
                .to_numpy()
                .astype(float)
            )
            values = values[np.isfinite(values)]
            if values.size > 0:
                pools[column] = values
        return cls(pools=pools, seed=seed)

    def has(self, name: str) -> bool:
        return name in self.pools

    def fill(self, name: str, value: Any, key: int, index: int) -> float:
        """Return ``value`` when finite, else a seeded draw from the pool."""
        if value is not None:
            try:
                numeric = float(value)
            except (TypeError, ValueError):
                numeric = float("nan")
            if np.isfinite(numeric):
                return numeric
        if name not in self.pools:
            raise KeyError(f"No source training pool for feature {name!r}")
        rng = np.random.default_rng(
            np.random.SeedSequence([self.seed, int(key), int(index), 7001])
        )
        return float(rng.choice(self.pools[name], size=1, replace=True)[0])


# ---------------------------------------------------------------------------
# SIVEP-Gripe admission-time features: C (clinical state) and F (full)
# ---------------------------------------------------------------------------

SIVEP_F_PRACTICE_FEATURES: tuple[str, ...] = (
    "unknown_count",
    "unknown_share",
    "unknown_age",
    "unknown_sex",
    "unknown_saturacao",
    "unknown_comorbidity",
    "unknown_symptom",
    "early_imaging",
    "early_sample",
    "vaccination_documented",
    "vaccination_value",
    "onset_to_admission_days",
    "onset_delay_missing",
)


def sivep_delay_value(record: Mapping[str, Any]) -> float | None:
    """Onset-to-admission delay in days, only when onset is on/before admission."""
    admission = record.get("admission_date")
    onset = record.get("onset_date")
    if admission is None or onset is None:
        return None
    try:
        delta = (admission - onset).days
    except AttributeError:
        return None
    if delta < 0:
        # Onset dated after admission is not an admission-time input.
        return None
    return float(delta)


def fit_sivep_filler(
    source_records: pl.DataFrame,
    seed: int = 20261215,
) -> ColumnDistributionFiller:
    """Fit SIVEP C/practice pools on source-training records only."""
    pools_frame = source_records.with_columns(
        pl.Series(
            "onset_to_admission_days",
            [sivep_delay_value(row) for row in source_records.iter_rows(named=True)],
            dtype=pl.Float64,
        )
    )
    columns = [
        *SIVEP_CLINICAL_FIELDS,
        "vacina_cov",
        "onset_to_admission_days",
    ]
    filler = ColumnDistributionFiller.fit(pools_frame, columns, seed=seed)
    # vaccination_value is the binary vaccination record when documented.
    if filler.has("vacina_cov"):
        filler.pools["vaccination_value"] = filler.pools["vacina_cov"]
    elif filler.has("febre"):
        # Fallback source binary pool when vaccination is entirely undocumented.
        filler.pools["vaccination_value"] = filler.pools["febre"]
    return filler


def sivep_feature_names(
    delay_in_clinical: bool = False,
    include_quarter: bool = False,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return ``(C_features, F_features)`` for the SIVEP T1 views."""
    clinical = list(SIVEP_CLINICAL_FIELDS)
    practice = list(SIVEP_F_PRACTICE_FEATURES)
    if delay_in_clinical:
        clinical.append("onset_to_admission_days")
        practice.remove("onset_to_admission_days")
    if include_quarter:
        clinical.append("quarter_index")
    return tuple(clinical), tuple(clinical + practice)


def _is_missing(value: Any) -> bool:
    if value is None:
        return True
    try:
        return not bool(np.isfinite(float(value)))
    except (TypeError, ValueError):
        return True


def extract_sivep_features(
    record: Mapping[str, Any],
    filler: ColumnDistributionFiller,
    delay_in_clinical: bool = False,
    include_quarter: bool = False,
) -> tuple[dict[str, float], dict[str, float]]:
    """Extract C and F features for one SIVEP hospitalisation at admission.

    C contains only clinical-state features with seeded source-distribution
    fills and no unknown/missing indicators. F adds practice signals computed
    strictly from admission-time information (dates on or before admission).
    """
    key = int(record.get("record_id", 0))
    clinical_names, _ = sivep_feature_names(
        delay_in_clinical=delay_in_clinical, include_quarter=include_quarter
    )
    c_features: dict[str, float] = {}
    for index, name in enumerate(clinical_names):
        if name == "quarter_index":
            quarter_value = record.get("quarter_index")
            if quarter_value is None and record.get("quarter") is not None:
                quarter_text = str(record.get("quarter"))
                year_text, _, q_text = quarter_text.partition("Q")
                try:
                    quarter_value = (int(year_text) - 2021) * 4 + int(q_text)
                except ValueError:
                    quarter_value = None
            c_features[name] = filler.fill(
                "quarter_index", quarter_value, key, index
            ) if filler.has("quarter_index") else float(quarter_value or 0)
            continue
        source_value: Any
        if name == "onset_to_admission_days":
            source_value = sivep_delay_value(record)
        elif name == "vaccination_value":
            source_value = record.get("vacina_cov")
        else:
            source_value = record.get(name)
        c_features[name] = filler.fill(name, source_value, key, index)

    # Missing/unknown indicators use the raw canonical record (before filling).
    unknown_fields = list(SIVEP_CLINICAL_FIELDS)
    unknown_mask = {name: _is_missing(record.get(name)) for name in unknown_fields}
    # age_years is stored as float or None; sex_male likewise.
    unknown_count = float(sum(1 for flag in unknown_mask.values() if flag))
    unknown_share = float(unknown_count / max(len(unknown_fields), 1))
    comorbidity_unknown = any(
        unknown_mask[name] for name in SIVEP_COMORBIDITY_FIELDS if name in unknown_mask
    )
    symptom_unknown = any(
        unknown_mask[name] for name in SIVEP_SYMPTOM_FIELDS if name in unknown_mask
    )

    admission = record.get("admission_date")
    imaging_dates = [
        date_value
        for date_value in (record.get("xray_date"), record.get("tomo_date"))
        if date_value is not None
    ]
    early_imaging = float(
        any(admission is not None and date_value <= admission for date_value in imaging_dates)
    )
    sample_date = record.get("sample_date")
    early_sample = float(
        sample_date is not None and admission is not None and sample_date <= admission
    )
    vaccination_documented = float(record.get("vacina_cov") is not None)
    vaccination_value = filler.fill(
        "vaccination_value" if filler.has("vaccination_value") else "vacina_cov",
        record.get("vacina_cov"),
        key,
        9001,
    )
    delay = sivep_delay_value(record)
    onset_delay_missing = float(delay is None)
    delay_filled = filler.fill("onset_to_admission_days", delay, key, 9002)

    practice: dict[str, float] = {
        "unknown_count": unknown_count,
        "unknown_share": unknown_share,
        "unknown_age": float(unknown_mask.get("age_years", False)),
        "unknown_sex": float(unknown_mask.get("sex_male", False)),
        "unknown_saturacao": float(unknown_mask.get("saturacao", False)),
        "unknown_comorbidity": float(comorbidity_unknown),
        "unknown_symptom": float(symptom_unknown),
        "early_imaging": early_imaging,
        "early_sample": early_sample,
        "vaccination_documented": vaccination_documented,
        "vaccination_value": vaccination_value,
        "onset_to_admission_days": delay_filled,
        "onset_delay_missing": onset_delay_missing,
    }
    if delay_in_clinical:
        practice.pop("onset_to_admission_days")
    f_features = {**c_features, **practice}
    return c_features, f_features


def build_sivep_view_table(
    cohort: pl.DataFrame,
    filler: ColumnDistributionFiller,
    view: str = "C",
    delay_in_clinical: bool = False,
    include_quarter: bool = False,
) -> pl.DataFrame:
    """Build the C or F feature table for a SIVEP cohort."""
    if view not in ("C", "F"):
        raise ValueError("view must be 'C' or 'F' for SIVEP")
    clinical_names, f_names = sivep_feature_names(
        delay_in_clinical=delay_in_clinical, include_quarter=include_quarter
    )
    names = clinical_names if view == "C" else f_names
    if cohort.is_empty():
        return pl.DataFrame(schema={"record_id": pl.Int64, "hospitalid": pl.String})
    rows: list[dict[str, Any]] = []
    for record in cohort.iter_rows(named=True):
        c_features, f_features = extract_sivep_features(
            record,
            filler,
            delay_in_clinical=delay_in_clinical,
            include_quarter=include_quarter,
        )
        chosen = c_features if view == "C" else f_features
        rows.append(
            {
                "record_id": int(record["record_id"]),
                "hospitalid": str(record["hospital_id"]),
                "admission_date": record.get("admission_date"),
                "quarter": record.get("quarter"),
                "quarter_index": record.get("quarter_index"),
                "y_t1": record.get("y_t1"),
                "outcome_known": bool(record.get("outcome_known", False)),
                **{name: chosen[name] for name in names},
            }
        )
    return pl.DataFrame(rows).sort("record_id")


# ---------------------------------------------------------------------------
# CinC 2019 causal time-series features: C, V and F views
# ---------------------------------------------------------------------------

CINC_LOOKBACK_HOURS = 24


def cinc_series_for_view(view: str) -> tuple[str, ...]:
    if view == "C":
        return CINC_CLINICAL_SERIES
    if view in ("V", "F"):
        return CINC_CLINICAL_SERIES + CINC_LAB_SERIES
    raise ValueError("view must be 'C', 'V' or 'F'")


def cinc_feature_names(view: str) -> tuple[str, ...]:
    series = cinc_series_for_view(view)
    names: list[str] = ["age", "sex_male"]
    for variable in series:
        names.extend(f"{variable}_{stat}" for stat in SUMMARY_STATISTICS)
    if view == "F":
        for variable in series:
            names.extend(
                [
                    f"{variable}_count",
                    f"{variable}_median_interval",
                    f"{variable}_time_since_last",
                    f"{variable}_missing",
                ]
            )
        names.extend(["total_measurement_count", "measurement_rate"])
    return tuple(names)


def build_cinc_hourly_medians(timeseries: pl.DataFrame) -> pl.DataFrame:
    """Long hourly medians per CinC record and variable (causal bins)."""
    series = CINC_CLINICAL_SERIES + CINC_LAB_SERIES
    frames: list[pl.DataFrame] = []
    for variable in series:
        if variable not in timeseries.columns:
            continue
        frame = (
            timeseries.select(
                pl.col("record_id").cast(pl.Int64),
                pl.lit(variable, dtype=pl.String).alias("variable"),
                pl.col("hour").cast(pl.Int64).alias("hour_bin"),
                pl.col(variable).cast(pl.Float64, strict=False).alias("value"),
            )
            .filter(pl.col("value").is_not_null() & pl.col("value").is_finite())
            .group_by(["record_id", "variable", "hour_bin"])
            .agg(pl.col("value").median().alias("value"))
        )
        frames.append(frame)
    if not frames:
        return pl.DataFrame(
            schema={
                "record_id": pl.Int64,
                "variable": pl.String,
                "hour_bin": pl.Int64,
                "value": pl.Float64,
            }
        )
    return pl.concat(frames, how="vertical").sort(["record_id", "variable", "hour_bin"])


def fit_cinc_gap_filler(
    source_timeseries: pl.DataFrame,
    source_patients: pl.DataFrame | None = None,
    seed: int = 20261215,
) -> SourceGapFiller:
    """Fit source-distribution hourly pools for CinC C/V gap filling."""
    hourly = build_cinc_hourly_medians(source_timeseries)
    pools: dict[str, np.ndarray] = {}
    if not hourly.is_empty():
        for key, group in hourly.group_by("variable", maintain_order=True):
            values = group["value"].to_numpy().astype(float)
            values = values[np.isfinite(values)]
            if values.size > 0:
                pools[str(key[0])] = values
    static_pools: dict[str, np.ndarray] = {}
    if source_patients is not None and not source_patients.is_empty():
        for name in ("age", "sex_male"):
            if name in source_patients.columns:
                values = (
                    source_patients[name]
                    .cast(pl.Float64, strict=False)
                    .fill_null(float("nan"))
                    .to_numpy()
                    .astype(float)
                )
                values = values[np.isfinite(values)]
                if values.size > 0:
                    static_pools[name] = values
    return SourceGapFiller(pools=pools, static_pools=static_pools, seed=seed)


def extract_cinc_features(
    record_id: int,
    prediction_hour: int,
    static: Mapping[str, Any],
    hourly_medians: pl.DataFrame,
    timeseries: pl.DataFrame,
    filler: SourceGapFiller,
    view: str = "C",
    lookback_hours: int = CINC_LOOKBACK_HOURS,
) -> dict[str, float]:
    """Extract causal C, V or F features for one CinC record at hour t."""
    hour = int(prediction_hour)
    if hour < 1:
        raise ValueError("prediction_hour must be at least 1")
    if lookback_hours < 1:
        raise ValueError("lookback_hours must be positive")
    bins = list(range(max(1, hour - lookback_hours + 1), hour + 1))
    series = cinc_series_for_view(view)
    observed: dict[str, dict[int, float]] = {}
    if not hourly_medians.is_empty():
        window = hourly_medians.filter(
            (pl.col("record_id") == int(record_id))
            & (pl.col("hour_bin") >= bins[0])
            & (pl.col("hour_bin") <= bins[-1])
        )
        for row in window.iter_rows(named=True):
            variable = str(row["variable"])
            if variable in series:
                observed.setdefault(variable, {})[int(row["hour_bin"])] = float(row["value"])

    age_value = static.get("age")
    age_numeric = float(age_value) if age_value is not None else None
    sex_numeric = static.get("sex_male")
    sex_float = float(sex_numeric) if sex_numeric is not None else None
    features: dict[str, float] = {
        "age": filler.fill_static("age", age_numeric, record_id, hour),
        "sex_male": filler.fill_static("sex_male", sex_float, record_id, hour),
    }
    x = np.asarray(bins, dtype=float)
    x_centered = x - x.mean()
    denominator = float(np.sum(x_centered**2))
    for variable_index, variable in enumerate(series):
        if not filler.has_variable(variable):
            continue
        filled = filler.fill_series(
            variable=variable,
            observed=observed.get(variable, {}),
            bins=bins,
            stay_id=record_id,
            prediction_hour=hour,
            variable_index=variable_index,
        )
        features[f"{variable}_last"] = float(filled[-1])
        features[f"{variable}_mean"] = float(np.mean(filled))
        if denominator > 0.0:
            slope = float(np.sum(x_centered * (filled - filled.mean())) / denominator)
        else:
            slope = 0.0
        features[f"{variable}_slope"] = slope

    if view == "F":
        raw_window = timeseries.filter(
            (pl.col("record_id") == int(record_id))
            & (pl.col("hour") >= bins[0])
            & (pl.col("hour") <= bins[-1])
        )
        total_count = 0.0
        for variable in series:
            if variable not in raw_window.columns:
                continue
            present = raw_window.filter(
                pl.col(variable).cast(pl.Float64, strict=False).is_not_null()
                & pl.col(variable).cast(pl.Float64, strict=False).is_finite()
            )
            times = np.sort(present["hour"].cast(pl.Float64).to_numpy())
            count = int(times.size)
            total_count += count
            features[f"{variable}_count"] = float(count)
            if count == 0:
                features[f"{variable}_median_interval"] = float(lookback_hours)
                features[f"{variable}_time_since_last"] = float(lookback_hours)
                features[f"{variable}_missing"] = 1.0
            else:
                features[f"{variable}_time_since_last"] = float(hour - times[-1])
                if count >= 2:
                    features[f"{variable}_median_interval"] = float(np.median(np.diff(times)))
                else:
                    features[f"{variable}_median_interval"] = float(lookback_hours)
                features[f"{variable}_missing"] = 0.0
        features["total_measurement_count"] = total_count
        features["measurement_rate"] = float(total_count / max(len(bins) * len(series), 1))
    return features


def build_cinc_feature_table(
    timeseries: pl.DataFrame,
    windows: pl.DataFrame,
    patients: pl.DataFrame,
    filler: SourceGapFiller,
    view: str = "C",
    lookback_hours: int = CINC_LOOKBACK_HOURS,
) -> pl.DataFrame:
    """Extract causal CinC features for every row of ``windows``."""
    if windows.is_empty():
        return windows
    hourly = build_cinc_hourly_medians(timeseries)
    static_lookup = {
        int(row["record_id"]): {"age": row.get("age"), "sex_male": row.get("sex_male")}
        for row in patients.select("record_id", "age", "sex_male").iter_rows(named=True)
    }
    rows: list[dict[str, Any]] = []
    for window in windows.iter_rows(named=True):
        record_id = int(window["record_id"])
        features = extract_cinc_features(
            record_id=record_id,
            prediction_hour=int(window["prediction_hour"]),
            static=static_lookup.get(record_id, {}),
            hourly_medians=hourly,
            timeseries=timeseries,
            filler=filler,
            view=view,
            lookback_hours=lookback_hours,
        )
        rows.append(
            {
                "record_id": record_id,
                "hospitalid": str(window["hospitalid"]),
                "prediction_hour": int(window["prediction_hour"]),
                "y_t2": window.get("y_t2"),
                **features,
            }
        )
    return pl.DataFrame(rows).sort(["record_id", "prediction_hour"])


# ---------------------------------------------------------------------------
# Vectorised CinC 2019 causal feature extraction (T2 cross-system evaluation)
# ---------------------------------------------------------------------------

_U64 = np.uint64


def _splitmix64(values: np.ndarray) -> np.ndarray:
    """Vectorised SplitMix64 mixing for deterministic seeded gap-fill draws."""
    x = np.asarray(values, dtype=np.uint64)
    x = x + _U64(0x9E3779B97F4A7C15)
    x = (x ^ (x >> _U64(30))) * _U64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> _U64(27))) * _U64(0x94D049BB133111EB)
    return x ^ (x >> _U64(31))


def _cinc_hash(
    seed: int,
    record_id: np.ndarray,
    prediction_hour: np.ndarray,
    variable_index: int | np.ndarray,
    bin_code: np.ndarray,
) -> np.ndarray:
    """Deterministic counter-based hash keyed by (seed, record, hour, variable, bin)."""
    rec = np.asarray(record_id, dtype=np.uint64)
    pred = np.asarray(prediction_hour, dtype=np.uint64)
    var = np.asarray(variable_index, dtype=np.uint64)
    code = np.asarray(bin_code, dtype=np.uint64)
    mixed = _splitmix64(_U64(seed) ^ (rec + _U64(0x9E3779B97F4A7C15)))
    mixed = _splitmix64(mixed ^ (pred * _U64(0xBF58476D1CE4E5B9)))
    mixed = _splitmix64(mixed ^ (var * _U64(0x94D049BB133111EB)))
    return _splitmix64(mixed ^ (code * _U64(0xD6E8FEB86659FD93)))


def _cinc_uniform(hashed: np.ndarray) -> np.ndarray:
    return (hashed >> _U64(11)).astype(np.float64) / 9007199254740992.0


def _cinc_pool_draws(
    filler: SourceGapFiller,
    variable: str,
    record_ids: np.ndarray,
    prediction_hours: np.ndarray,
    variable_index: int,
    bin_hours: np.ndarray,
) -> np.ndarray:
    pool = filler.pools[variable]
    hashed = _cinc_hash(
        filler.seed, record_ids, prediction_hours, variable_index, bin_hours
    )
    draws = _cinc_uniform(hashed)
    indices = (draws * pool.size).astype(np.int64)
    return pool[np.minimum(indices, pool.size - 1)]


def _cinc_static_values(
    filler: SourceGapFiller,
    name: str,
    values: np.ndarray,
    record_ids: np.ndarray,
    prediction_hours: np.ndarray,
    code: int,
) -> np.ndarray:
    out = np.asarray(values, dtype=float).copy()
    missing = ~np.isfinite(out)
    if missing.any():
        pool = filler.static_pools[name]
        hashed = _cinc_hash(
            filler.seed,
            record_ids[missing],
            prediction_hours[missing],
            9001,
            np.full(int(missing.sum()), code, dtype=np.int64),
        )
        draws = _cinc_uniform(hashed)
        indices = (draws * pool.size).astype(np.int64)
        out[missing] = pool[np.minimum(indices, pool.size - 1)]
    return out


def _build_cinc_feature_columns_chunk(
    timeseries: pl.DataFrame,
    windows: pl.DataFrame,
    patients: pl.DataFrame,
    filler: SourceGapFiller,
    lookback_hours: int,
    need_practice: bool,
) -> tuple[list[str], dict[str, np.ndarray]]:
    series = CINC_CLINICAL_SERIES + CINC_LAB_SERIES
    series = tuple(v for v in series if v in timeseries.columns)
    record_ids = windows["record_id"].cast(pl.Int64).to_numpy()
    chunk_records = np.unique(record_ids)
    record_index = {int(record): i for i, record in enumerate(chunk_records)}
    n_records = chunk_records.size
    max_hour = int(timeseries["hour"].max()) if not timeseries.is_empty() else 0
    n_vars = len(series)
    var_index = {name: i for i, name in enumerate(series)}

    hourly = build_cinc_hourly_medians(timeseries)
    dense_hourly = np.full((n_records, max_hour + 1, n_vars), np.nan, dtype=float)
    if not hourly.is_empty():
        rec = np.fromiter(
            (record_index[int(v)] for v in hourly["record_id"].to_list()),
            dtype=np.int64,
            count=hourly.height,
        )
        hour_bin = hourly["hour_bin"].to_numpy().astype(np.int64)
        var_idx = np.fromiter(
            (var_index.get(str(v), -1) for v in hourly["variable"].to_list()),
            dtype=np.int64,
            count=hourly.height,
        )
        values = hourly["value"].to_numpy().astype(float)
        keep = (var_idx >= 0) & (hour_bin >= 0) & (hour_bin <= max_hour)
        dense_hourly[rec[keep], hour_bin[keep], var_idx[keep]] = values[keep]

    raw_count = np.zeros((n_records, max_hour + 1, n_vars), dtype=float)
    raw_rec = np.fromiter(
        (record_index[int(v)] for v in timeseries["record_id"].to_list()),
        dtype=np.int64,
        count=timeseries.height,
    )
    raw_hour = timeseries["hour"].to_numpy().astype(np.int64)
    raw_values = timeseries.select(
        [pl.col(name).cast(pl.Float64, strict=False) for name in series]
    ).to_numpy().astype(float)
    finite = np.isfinite(raw_values)
    hour_ok = (raw_hour >= 0) & (raw_hour <= max_hour)
    for vi in range(n_vars):
        np.add.at(
            raw_count[:, :, vi],
            (raw_rec[hour_ok], raw_hour[hour_ok]),
            finite[hour_ok, vi].astype(float),
        )

    next_diff = None
    since_last = None
    if need_practice:
        next_diff = np.full((n_records, max_hour + 1, n_vars), np.nan, dtype=float)
        since_last = np.full((n_records, max_hour + 1, n_vars), np.nan, dtype=float)
        hour_grid = np.arange(max_hour + 1, dtype=float)
        for vi in range(n_vars):
            presence = raw_count[:, :, vi] > 0.0
            rec_idx, hour_idx = np.nonzero(presence)
            if rec_idx.size >= 2:
                same = rec_idx[1:] == rec_idx[:-1]
                diffs = (hour_idx[1:] - hour_idx[:-1]).astype(float)
                next_diff[rec_idx[:-1][same], hour_idx[:-1][same], vi] = diffs[same]
            last = np.where(presence, hour_grid[None, :], -1.0)
            last = np.maximum.accumulate(last, axis=1)
            since_last[:, :, vi] = np.where(
                last >= 1.0, hour_grid[None, :] - last, np.nan
            )

    prediction_hour = windows["prediction_hour"].cast(pl.Int64).to_numpy()
    rec_local = np.fromiter(
        (record_index[int(v)] for v in record_ids),
        dtype=np.int64,
        count=record_ids.size,
    )
    n_windows = record_ids.size
    positions = np.arange(lookback_hours, dtype=np.int64)
    bin_hours = prediction_hour[:, None] - (lookback_hours - 1) + positions[None, :]
    valid = (bin_hours >= 1) & (bin_hours <= max_hour)
    bin_clipped = np.clip(bin_hours, 0, max_hour)
    n_valid = valid.sum(axis=1).astype(float)

    patient_sorted = patients.sort("record_id") if not patients.is_empty() else patients
    if not patient_sorted.is_empty():
        patient_ids = patient_sorted["record_id"].cast(pl.Int64).to_numpy()
        positions_in_patients = np.searchsorted(patient_ids, record_ids)
        positions_in_patients = np.clip(positions_in_patients, 0, patient_ids.size - 1)
        age_values = (
            patient_sorted["age"].cast(pl.Float64, strict=False).fill_null(np.nan).to_numpy()
            if "age" in patient_sorted.columns
            else np.full(n_windows, np.nan)
        )[positions_in_patients].astype(float)
        sex_values = (
            patient_sorted["sex_male"]
            .cast(pl.Float64, strict=False)
            .fill_null(np.nan)
            .to_numpy()
            if "sex_male" in patient_sorted.columns
            else np.full(n_windows, np.nan)
        )[positions_in_patients].astype(float)
    else:
        age_values = np.full(n_windows, np.nan)
        sex_values = np.full(n_windows, np.nan)

    features: dict[str, np.ndarray] = {
        "age": _cinc_static_values(
            filler, "age", age_values, record_ids, prediction_hour, 0
        ),
        "sex_male": _cinc_static_values(
            filler, "sex_male", sex_values, record_ids, prediction_hour, 1
        ),
    }
    x_hours = bin_hours.astype(float)
    x_mean = (x_hours * valid).sum(axis=1) / n_valid
    x_centered = np.where(valid, x_hours - x_mean[:, None], 0.0)
    denominator = (x_centered * x_centered).sum(axis=1)

    for vi, variable in enumerate(series):
        if variable not in filler.pools:
            continue
        observed = dense_hourly[rec_local[:, None], bin_clipped, vi]
        observed = np.where(valid, observed, np.nan)
        missing = valid & ~np.isfinite(observed)
        filled = np.where(valid, observed, 0.0)
        if missing.any():
            miss_rows, miss_cols = np.nonzero(missing)
            filled[miss_rows, miss_cols] = _cinc_pool_draws(
                filler,
                variable,
                record_ids[miss_rows],
                prediction_hour[miss_rows],
                vi,
                bin_hours[miss_rows, miss_cols],
            )
        last = filled[:, -1]
        mean = filled.sum(axis=1) / n_valid
        y_centered = filled - mean[:, None]
        numerator = (x_centered * y_centered).sum(axis=1)
        slope = np.where(denominator > 0.0, numerator / denominator, 0.0)
        features[f"{variable}_last"] = last
        features[f"{variable}_mean"] = mean
        features[f"{variable}_slope"] = slope

    if need_practice:
        total_count = np.zeros(n_windows, dtype=float)
        for vi, variable in enumerate(series):
            count_matrix = raw_count[rec_local[:, None], bin_clipped, vi] * valid
            count = count_matrix.sum(axis=1)
            total_count += count
            since = since_last[rec_local, prediction_hour, vi]
            time_since = np.where(
                count > 0.0,
                np.where(np.isfinite(since), since, float(lookback_hours)),
                float(lookback_hours),
            )
            diffs = next_diff[rec_local[:, None], bin_clipped, vi]
            with np.errstate(invalid="ignore"):
                in_window = (
                    valid
                    & np.isfinite(diffs)
                    & ((bin_hours + np.nan_to_num(diffs, nan=1e9)) <= prediction_hour[:, None])
                )
            diff_values = np.where(in_window, diffs, np.nan)
            has_diff = in_window.any(axis=1)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                medians = np.nanmedian(diff_values, axis=1)
            medians = np.where(count >= 2.0, medians, float(lookback_hours))
            medians = np.where(
                has_diff & np.isfinite(medians), medians, float(lookback_hours)
            )
            features[f"{variable}_count"] = count
            features[f"{variable}_median_interval"] = medians
            features[f"{variable}_time_since_last"] = time_since
            features[f"{variable}_missing"] = (count == 0.0).astype(float)
        features["total_measurement_count"] = total_count
        features["measurement_rate"] = total_count / np.maximum(
            n_valid * max(len(series), 1), 1.0
        )
    return list(series), features


def build_cinc_feature_tables_vectorised(
    timeseries: pl.DataFrame,
    windows: pl.DataFrame,
    patients: pl.DataFrame,
    filler: SourceGapFiller,
    views: Sequence[str] = ("C", "V", "F"),
    lookback_hours: int = CINC_LOOKBACK_HOURS,
    chunk_records: int = 256,
) -> dict[str, pl.DataFrame]:
    """Build CinC feature tables for several views in one vectorised pass.

    Causal semantics match :func:`extract_cinc_features` (hourly medians, last/
    mean/slope, seeded source-pool gap fills, practice counts for F). The
    seeded draws use a deterministic counter-based hash of
    (seed, record_id, prediction_hour, variable_index, hour_bin) so the full
    334,900-window corpus can be processed in vectorised chunks.
    """
    requested = tuple(dict.fromkeys(str(v) for v in views))
    for view in requested:
        if view not in ("C", "V", "F"):
            raise ValueError("view must be 'C', 'V' or 'F'")
    if windows.is_empty():
        return {view: windows for view in requested}
    need_practice = "F" in requested
    all_windows = windows.sort(["record_id", "prediction_hour"])
    unique_records = all_windows["record_id"].cast(pl.Int64).unique().sort().to_numpy()
    key_columns = ["record_id", "hospitalid", "prediction_hour", "y_t2"]
    collected: dict[str, list[pl.DataFrame]] = {view: [] for view in requested}
    for start in range(0, unique_records.size, int(chunk_records)):
        chunk = unique_records[start : start + int(chunk_records)].tolist()
        chunk_windows = all_windows.filter(pl.col("record_id").cast(pl.Int64).is_in(chunk))
        chunk_timeseries = timeseries.filter(
            pl.col("record_id").cast(pl.Int64).is_in(chunk)
        )
        chunk_patients = patients.filter(
            pl.col("record_id").cast(pl.Int64).is_in(chunk)
        )
        series, features = _build_cinc_feature_columns_chunk(
            chunk_timeseries,
            chunk_windows,
            chunk_patients,
            filler,
            lookback_hours=lookback_hours,
            need_practice=need_practice,
        )
        base = {
            "record_id": chunk_windows["record_id"].cast(pl.Int64).to_numpy(),
            "hospitalid": chunk_windows["hospitalid"].cast(pl.String).to_numpy(),
            "prediction_hour": chunk_windows["prediction_hour"].cast(pl.Int64).to_numpy(),
            "y_t2": chunk_windows["y_t2"].cast(pl.Int64).to_numpy(),
        }
        for view in requested:
            names = [n for n in cinc_feature_names(view) if n in features]
            columns = {name: base[name] for name in key_columns}
            columns.update({name: features[name] for name in names})
            collected[view].append(pl.DataFrame(columns))
    tables: dict[str, pl.DataFrame] = {}
    for view in requested:
        if collected[view]:
            table = pl.concat(collected[view], how="vertical").sort(
                ["record_id", "prediction_hour"]
            )
        else:
            table = pl.DataFrame(
                schema={
                    "record_id": pl.Int64,
                    "hospitalid": pl.String,
                    "prediction_hour": pl.Int64,
                    "y_t2": pl.Int64,
                }
            )
        tables[view] = table
    return tables


def build_cinc_sequence_matrix(
    timeseries: pl.DataFrame,
    windows: pl.DataFrame,
    patients: pl.DataFrame,
    filler: SourceGapFiller,
    lookback_hours: int = CINC_LOOKBACK_HOURS,
    chunk_records: int = 256,
) -> tuple[np.ndarray, np.ndarray, pl.DataFrame, tuple[str, ...]]:
    """Build causal hourly sequences for the T2 GRU robustness check.

    Returns ``(sequences, static, keys, series)`` where ``sequences`` has shape
    ``(n_windows, lookback_hours, n_series)`` with hourly source-pool draws for
    missing cells, ``static`` has ``(age, sex_male)``, and ``keys`` holds
    ``record_id, hospitalid, prediction_hour, y_t2`` sorted by record/hour.
    """
    series = tuple(
        variable
        for variable in CINC_CLINICAL_SERIES + CINC_LAB_SERIES
        if variable in timeseries.columns
    )
    if windows.is_empty():
        return (
            np.zeros((0, lookback_hours, len(series)), dtype=np.float32),
            np.zeros((0, 2), dtype=np.float32),
            windows,
            series,
        )
    all_windows = windows.sort(["record_id", "prediction_hour"])
    unique_records = all_windows["record_id"].cast(pl.Int64).unique().sort().to_numpy()
    sequence_parts: list[np.ndarray] = []
    static_parts: list[np.ndarray] = []
    key_parts: list[pl.DataFrame] = []
    var_index = {name: index for index, name in enumerate(series)}
    for start in range(0, unique_records.size, int(chunk_records)):
        chunk = unique_records[start : start + int(chunk_records)].tolist()
        chunk_windows = all_windows.filter(
            pl.col("record_id").cast(pl.Int64).is_in(chunk)
        )
        chunk_timeseries = timeseries.filter(
            pl.col("record_id").cast(pl.Int64).is_in(chunk)
        )
        chunk_patients = patients.filter(pl.col("record_id").cast(pl.Int64).is_in(chunk))
        record_index = {int(record): i for i, record in enumerate(chunk)}
        n_records = len(chunk)
        max_hour = int(chunk_timeseries["hour"].max()) if not chunk_timeseries.is_empty() else 0
        hourly = build_cinc_hourly_medians(chunk_timeseries)
        dense = np.full((n_records, max_hour + 1, len(series)), np.nan, dtype=float)
        if not hourly.is_empty():
            rec = np.fromiter(
                (record_index[int(v)] for v in hourly["record_id"].to_list()),
                dtype=np.int64,
                count=hourly.height,
            )
            hour_bin = hourly["hour_bin"].to_numpy().astype(np.int64)
            var_idx = np.fromiter(
                (var_index.get(str(v), -1) for v in hourly["variable"].to_list()),
                dtype=np.int64,
                count=hourly.height,
            )
            values = hourly["value"].to_numpy().astype(float)
            keep = (var_idx >= 0) & (hour_bin >= 0) & (hour_bin <= max_hour)
            dense[rec[keep], hour_bin[keep], var_idx[keep]] = values[keep]
        record_ids = chunk_windows["record_id"].cast(pl.Int64).to_numpy()
        prediction_hour = chunk_windows["prediction_hour"].cast(pl.Int64).to_numpy()
        rec_local = np.fromiter(
            (record_index[int(v)] for v in record_ids),
            dtype=np.int64,
            count=record_ids.size,
        )
        n_windows = record_ids.size
        positions = np.arange(lookback_hours, dtype=np.int64)
        bin_hours = prediction_hour[:, None] - (lookback_hours - 1) + positions[None, :]
        valid = (bin_hours >= 1) & (bin_hours <= max_hour)
        bin_clipped = np.clip(bin_hours, 0, max_hour)
        sequence = np.zeros((n_windows, lookback_hours, len(series)), dtype=np.float32)
        bin_code = (bin_hours + lookback_hours).astype(np.uint64)
        for vi, variable in enumerate(series):
            observed = dense[rec_local[:, None], bin_clipped, vi]
            observed = np.where(valid, observed, np.nan)
            missing = ~np.isfinite(observed)
            filled = np.where(missing, 0.0, observed)
            if missing.any() and variable in filler.pools:
                miss_rows, miss_cols = np.nonzero(missing)
                filled[miss_rows, miss_cols] = _cinc_pool_draws(
                    filler,
                    variable,
                    record_ids[miss_rows],
                    prediction_hour[miss_rows],
                    vi,
                    bin_code[miss_rows, miss_cols],
                )
            sequence[:, :, vi] = filled.astype(np.float32)
        patient_sorted = (
            chunk_patients.sort("record_id") if not chunk_patients.is_empty() else chunk_patients
        )
        if not patient_sorted.is_empty():
            patient_ids = patient_sorted["record_id"].cast(pl.Int64).to_numpy()
            pos = np.searchsorted(patient_ids, record_ids)
            pos = np.clip(pos, 0, patient_ids.size - 1)
            age_values = (
                patient_sorted["age"]
                .cast(pl.Float64, strict=False)
                .fill_null(np.nan)
                .to_numpy()
                if "age" in patient_sorted.columns
                else np.full(n_windows, np.nan)
            )[pos].astype(float)
            sex_values = (
                patient_sorted["sex_male"]
                .cast(pl.Float64, strict=False)
                .fill_null(np.nan)
                .to_numpy()
                if "sex_male" in patient_sorted.columns
                else np.full(n_windows, np.nan)
            )[pos].astype(float)
        else:
            age_values = np.full(n_windows, np.nan)
            sex_values = np.full(n_windows, np.nan)
        age_filled = _cinc_static_values(
            filler, "age", age_values, record_ids, prediction_hour, 0
        )
        sex_filled = _cinc_static_values(
            filler, "sex_male", sex_values, record_ids, prediction_hour, 1
        )
        static_parts.append(
            np.column_stack([age_filled, sex_filled]).astype(np.float32)
        )
        sequence_parts.append(sequence)
        key_parts.append(
            chunk_windows.select("record_id", "hospitalid", "prediction_hour", "y_t2")
        )
    sequences = np.concatenate(sequence_parts, axis=0)
    static = np.concatenate(static_parts, axis=0)
    keys = pl.concat(key_parts, how="vertical").sort(["record_id", "prediction_hour"])
    return sequences, static, keys, series


# ---------------------------------------------------------------------------
# Phase 3 design D1 (task T3): care-process signals by the 48 h landmark
# ---------------------------------------------------------------------------

# Dated care events allowed in the T3 F view. SUPORT_VEN has no date and is
# never used; outcome, closure and classification fields are never inputs.
SIVEP_LANDMARK_EVENTS: tuple[str, ...] = (
    "icu_date",
    "antiviral_date",
    "sample_date",
    "pcr_date",
    "antigen_date",
    "xray_date",
    "tomo_date",
)
SIVEP_LANDMARK_FEATURES: tuple[str, ...] = (
    *(f"{event.removesuffix('_date')}_by_landmark" for event in SIVEP_LANDMARK_EVENTS),
    "care_events_by_landmark",
)


def add_sivep_landmark_features(
    f_table: pl.DataFrame, records: pl.DataFrame, last_input_day: int
) -> pl.DataFrame:
    """Append T3 care-process flags to an F view table.

    A flag is 1 when the event is dated on or before admission +
    ``last_input_day`` days; later or missing dates give 0, so nothing dated
    after the landmark can change a feature.
    """
    landmark = pl.col("admission_date") + pl.duration(days=last_input_day)
    flags = records.select(
        "record_id",
        *(
            (pl.col(event).is_not_null() & (pl.col(event) <= landmark))
            .cast(pl.Float64)
            .alias(name)
            for event, name in zip(SIVEP_LANDMARK_EVENTS, SIVEP_LANDMARK_FEATURES[:-1], strict=True)
        ),
    ).with_columns(
        pl.sum_horizontal(list(SIVEP_LANDMARK_FEATURES[:-1])).alias(
            SIVEP_LANDMARK_FEATURES[-1]
        )
    )
    return f_table.join(flags, on="record_id", how="left")
