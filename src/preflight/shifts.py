"""Controlled, label-preserving practice shifts (OSF j254u).

Shift strength is drawn per hospital from a pre-registered distribution that
is independent of the hospital's analysis role. Every shift function only
touches practice signals or case-mix sampling; outcome labels are never
modified.

Families:
* ``documentation``: flip known F-only fields (onset/sample/imaging dates,
  vaccination documentation) to unknown at a hospital-specific rate;
* ``ordering``: drop or add early-imaging and sample indicators;
* ``timing``: scale or jitter onset-to-admission delay;
* ``cinc_lab``: thin laboratory draws, delay laboratory timestamps, or scale
  measurement frequency on CinC time series;
* ``decoy``: case-mix reweighting by age (a shift CPD is not designed to
  detect);
* ``novel``: apply one family only to test hospitals (role ``D``).
"""

from __future__ import annotations

import datetime as _dt
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import polars as pl

from preflight.adapters import CINC_LAB_SERIES

SHIFT_FAMILIES: tuple[str, ...] = (
    "documentation",
    "ordering",
    "timing",
    "cinc_lab",
    "decoy",
)
LABEL_COLUMNS: tuple[str, ...] = ("y_t1", "y_t2", "outcome_known", "outcome_code")


def draw_shift_strengths(
    hospital_ids: Sequence[str],
    seed: int,
    loc: float = 0.5,
    scale: float = 0.2,
    low: float = 0.0,
    high: float = 1.0,
    roles: Mapping[str, str] | None = None,
    only_role: str | None = None,
) -> dict[str, float]:
    """Draw a per-hospital shift strength independent of hospital role.

    ``roles`` is accepted for interface clarity but never enters the random
    draw; ``only_role`` zeroes non-matching hospitals after drawing (the
    novel-shift regime applies one family only to test hospitals).
    """
    ids = sorted(str(h) for h in hospital_ids)
    rng = np.random.default_rng(int(seed))
    draws = rng.normal(float(loc), float(scale), size=len(ids))
    strengths = {
        hospital_id: float(np.clip(draws[index], low, high))
        for index, hospital_id in enumerate(ids)
    }
    if only_role is not None and roles is not None:
        strengths = {
            hospital_id: (value if roles.get(hospital_id) == only_role else 0.0)
            for hospital_id, value in strengths.items()
        }
    return strengths


def _rng(seed: int, *keys: int) -> np.random.Generator:
    return np.random.default_rng(np.random.SeedSequence([int(seed), *[int(k) for k in keys]]))


def _labels_untouched(before: pl.DataFrame, after: pl.DataFrame) -> None:
    """Assert every record keeps its original label values after a shift."""
    shared = [c for c in LABEL_COLUMNS if c in before.columns and c in after.columns]
    if not shared:
        return
    if "record_id" in before.columns and "record_id" in after.columns:
        lookup = {
            int(row["record_id"]): tuple(row[column] for column in shared)
            for row in before.select("record_id", *shared).iter_rows(named=True)
        }
        for row in after.select("record_id", *shared).iter_rows(named=True):
            record_id = int(row["record_id"])
            if record_id not in lookup:
                raise AssertionError(f"Shift introduced unknown record_id {record_id}")
            observed = tuple(row[column] for column in shared)
            if observed != lookup[record_id]:
                raise AssertionError(
                    f"Shift modified labels for record {record_id}: "
                    f"{lookup[record_id]} -> {observed}"
                )
        return
    for column in shared:
        if not before[column].equals(after[column]):
            raise AssertionError(f"Shift modified label column {column!r}")


def _hospital_seed_offset(hospital_id: str) -> int:
    return sum((index + 1) * ord(char) for index, char in enumerate(str(hospital_id)))


def apply_documentation_corruption(
    records: pl.DataFrame,
    strengths: Mapping[str, float],
    seed: int = 20261215,
) -> pl.DataFrame:
    """Flip known F-only fields to unknown at a hospital-specific rate."""
    if records.is_empty():
        return records
    out = records.clone()
    f_only_dates = [
        column
        for column in ("onset_date", "sample_date", "xray_date", "tomo_date")
        if column in out.columns
    ]
    hospital_ids = out["hospital_id"].cast(pl.String).to_list()
    updates: dict[str, list[Any]] = {column: [] for column in f_only_dates}
    has_vaccine = "vacina_cov" in out.columns
    vaccine_values: list[float | None] = []
    for row_index, hospital_id in enumerate(hospital_ids):
        rate = float(strengths.get(str(hospital_id), 0.0))
        rng = _rng(seed, row_index, _hospital_seed_offset(str(hospital_id)), 11)
        for column in f_only_dates:
            value = out[column][row_index]
            if value is not None and rate > 0.0 and rng.random() < rate:
                updates[column].append(None)
            else:
                updates[column].append(value)
        if has_vaccine:
            value = out["vacina_cov"][row_index]
            if value is not None and rate > 0.0 and rng.random() < rate:
                vaccine_values.append(None)
            else:
                vaccine_values.append(value)
    for column in f_only_dates:
        out = out.with_columns(
            pl.Series(column, updates[column], dtype=out.schema[column])
        )
    if has_vaccine:
        out = out.with_columns(
            pl.Series("vacina_cov", vaccine_values, dtype=pl.Float64)
        )
    _labels_untouched(records, out)
    return out


def apply_ordering_shift(
    records: pl.DataFrame,
    strengths: Mapping[str, float],
    seed: int = 20261215,
) -> pl.DataFrame:
    """Drop or add early-imaging and sample indicators at hospital rate."""
    if records.is_empty():
        return records
    out = records.clone()
    date_columns = [c for c in ("sample_date", "xray_date", "tomo_date") if c in out.columns]
    if "admission_date" not in out.columns:
        return out
    values: dict[str, list[Any]] = {column: [] for column in date_columns}
    for row_index, row in enumerate(out.iter_rows(named=True)):
        hospital_id = str(row["hospital_id"])
        rate = float(strengths.get(hospital_id, 0.0))
        rng = _rng(seed, row_index, _hospital_seed_offset(hospital_id), 23)
        # Direction is hospital-specific: some sites add indicators, some drop.
        add_direction = bool((_hospital_seed_offset(hospital_id) + int(seed)) % 2 == 0)
        admission = row.get("admission_date")
        for column in date_columns:
            value = row.get(column)
            if rate <= 0.0 or admission is None or rng.random() >= rate:
                values[column].append(value)
            elif add_direction:
                values[column].append(value if value is not None else admission)
            else:
                values[column].append(None)
    for column in date_columns:
        out = out.with_columns(pl.Series(column, values[column], dtype=out.schema[column]))
    _labels_untouched(records, out)
    return out


def apply_timing_shift(
    records: pl.DataFrame,
    strengths: Mapping[str, float],
    seed: int = 20261215,
) -> pl.DataFrame:
    """Scale or jitter onset-to-admission delay, keeping onset <= admission."""
    if records.is_empty() or "onset_date" not in records.columns:
        return records
    out = records.clone()
    onsets: list[Any] = []
    for row_index, row in enumerate(out.iter_rows(named=True)):
        hospital_id = str(row["hospital_id"])
        rate = float(strengths.get(hospital_id, 0.0))
        admission = row.get("admission_date")
        onset = row.get("onset_date")
        if admission is None or onset is None or rate <= 0.0:
            onsets.append(onset)
            continue
        rng = _rng(seed, row_index, _hospital_seed_offset(hospital_id), 37)
        delay = max((admission - onset).days, 0)
        jitter = int(round(rng.normal(0.0, max(rate, 0.0) * 4.0)))
        new_delay = max(0, int(round(delay * (1.0 + rate))) + jitter)
        onsets.append(admission - _dt.timedelta(days=new_delay))
    out = out.with_columns(pl.Series("onset_date", onsets, dtype=pl.Date))
    _labels_untouched(records, out)
    return out


def apply_decoy_reweighting(
    records: pl.DataFrame,
    strengths: Mapping[str, float],
    seed: int = 20261215,
) -> pl.DataFrame:
    """Case-mix reweighting by age within each hospital (label-preserving).

    Rows are resampled with replacement with weights favouring older ages
    according to the hospital's strength; the hospital size is preserved and
    copied rows keep their original labels.
    """
    if records.is_empty() or "age_years" not in records.columns:
        return records
    frames: list[pl.DataFrame] = []
    for key, group in records.group_by("hospital_id", maintain_order=True):
        hospital_id = str(key[0])
        rate = float(strengths.get(hospital_id, 0.0))
        n = group.height
        if rate <= 0.0 or n == 0:
            frames.append(group)
            continue
        rng = _rng(seed, _hospital_seed_offset(hospital_id), 53)
        ages = (
            group["age_years"]
            .cast(pl.Float64, strict=False)
            .fill_null(float(np.nanmedian(group["age_years"].cast(pl.Float64))))
            .to_numpy()
        )
        spread = float(np.std(ages)) if np.std(ages) > 0 else 1.0
        logits = rate * (ages - float(np.mean(ages))) / spread
        probabilities = np.exp(logits - np.max(logits))
        probabilities = probabilities / probabilities.sum()
        indices = rng.choice(n, size=n, replace=True, p=probabilities)
        frames.append(group[indices.tolist()])
    out = pl.concat(frames, how="vertical").sort("record_id")
    _labels_untouched(records, out)
    return out


def apply_cinc_shift(
    timeseries: pl.DataFrame,
    strengths: Mapping[str, float],
    family: str,
    seed: int = 20261215,
) -> pl.DataFrame:
    """Apply a CinC 2019 laboratory practice shift (label-preserving).

    ``family`` is one of ``thin_labs`` (drop laboratory values), ``delay_labs``
    (shift laboratory values to later hours), or ``frequency`` (scale
    measurement frequency by duplicating/thinning laboratory rows).
    """
    if timeseries.is_empty():
        return timeseries
    lab_columns = [column for column in CINC_LAB_SERIES if column in timeseries.columns]
    if not lab_columns:
        return timeseries
    out = timeseries.clone()
    if family == "delay_labs":
        frames: list[pl.DataFrame] = []
        for _key, group in out.group_by("record_id", maintain_order=True):
            system = str(group["hospitalid"][0])
            rate = float(strengths.get(system, 0.0))
            ordered = group.sort("hour")
            lag = int(round(rate * 6.0))
            if lag <= 0:
                frames.append(ordered)
                continue
            shifted = ordered.with_columns(
                [pl.col(column).shift(lag).alias(column) for column in lab_columns]
            )
            frames.append(shifted)
        out = pl.concat(frames, how="vertical").sort(["record_id", "hour"])
        return out
    if family in ("thin_labs", "frequency"):
        rng = np.random.default_rng(int(seed))
        for column in lab_columns:
            values = out[column].cast(pl.Float64, strict=False).to_numpy()
            systems = out["hospitalid"].cast(pl.String).to_list()
            rates = np.asarray([float(strengths.get(str(s), 0.0)) for s in systems])
            mask = rng.random(values.size) < rates
            if family == "frequency":
                # Frequency scaling: thin half of the affected cells and keep the rest.
                mask = mask & (rng.random(values.size) < 0.5)
            cleaned = [
                None if (mask[index] or not np.isfinite(value)) else float(value)
                for index, value in enumerate(values)
            ]
            out = out.with_columns(pl.Series(column, cleaned, dtype=pl.Float64))
        return out
    raise ValueError(f"Unknown CinC shift family: {family}")


def apply_shift(
    records: pl.DataFrame,
    strengths: Mapping[str, float],
    family: str,
    seed: int = 20261215,
    cinc_family: str = "thin_labs",
) -> pl.DataFrame:
    """Dispatch one controlled shift family on canonical records or time series."""
    if family == "documentation":
        return apply_documentation_corruption(records, strengths, seed=seed)
    if family == "ordering":
        return apply_ordering_shift(records, strengths, seed=seed)
    if family == "timing":
        return apply_timing_shift(records, strengths, seed=seed)
    if family == "decoy":
        return apply_decoy_reweighting(records, strengths, seed=seed)
    if family == "cinc_lab":
        return apply_cinc_shift(records, strengths, family=cinc_family, seed=seed)
    raise ValueError(f"Unknown shift family: {family}")


def build_shift_plan(
    hospital_ids: Sequence[str],
    family: str,
    seed: int,
    roles: Mapping[str, str] | None = None,
    novel_shift: bool = False,
    test_role: str = "D",
    loc: float = 0.5,
    scale: float = 0.2,
    low: float = 0.0,
    high: float = 1.0,
) -> dict[str, float]:
    """Draw a per-hospital strength map, optionally restricted to test role."""
    if family not in (*SHIFT_FAMILIES, "cinc_lab"):
        raise ValueError(f"Unknown shift family: {family}")
    only_role = test_role if novel_shift else None
    return draw_shift_strengths(
        hospital_ids,
        seed=seed,
        loc=loc,
        scale=scale,
        low=low,
        high=high,
        roles=roles,
        only_role=only_role,
    )
