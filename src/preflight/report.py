"""Aggregate export helpers with small-group suppression."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

MIN_GROUP_PATIENTS = 10


def suppress_small_groups(
    rows: Iterable[Mapping[str, Any]], min_patients: int = MIN_GROUP_PATIENTS
) -> list[dict[str, Any]]:
    """Drop aggregate rows representing fewer than ``min_patients`` patients.

    Every row must carry an ``n_patients`` field. The minimum threshold cannot
    be set below 10, matching the project's hard rule.
    """
    if min_patients < MIN_GROUP_PATIENTS:
        raise ValueError(f"min_patients cannot be below {MIN_GROUP_PATIENTS}")
    kept: list[dict[str, Any]] = []
    for row in rows:
        if "n_patients" not in row:
            raise KeyError("Every aggregate row must include n_patients")
        n_patients = int(row["n_patients"])
        if n_patients >= min_patients:
            kept.append(dict(row))
    return kept


def assert_no_small_groups(
    rows: Iterable[Mapping[str, Any]], min_patients: int = MIN_GROUP_PATIENTS
) -> None:
    """Raise ``AssertionError`` if any exported row violates suppression."""
    if min_patients < MIN_GROUP_PATIENTS:
        raise ValueError(f"min_patients cannot be below {MIN_GROUP_PATIENTS}")
    for row in rows:
        if "n_patients" not in row:
            raise AssertionError("Aggregate row is missing n_patients")
        if int(row["n_patients"]) < min_patients:
            raise AssertionError(
                f"Aggregate row has n_patients={row['n_patients']} < {min_patients}"
            )


def export_aggregates_json(
    rows: Sequence[Mapping[str, Any]],
    path: str | Path,
    metadata: Mapping[str, Any] | None = None,
    min_patients: int = MIN_GROUP_PATIENTS,
) -> Path:
    """Suppress small groups and write an aggregate JSON export."""
    suppressed = suppress_small_groups(rows, min_patients=min_patients)
    assert_no_small_groups(suppressed, min_patients=min_patients)
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": "preflight-aggregate-v1",
        "min_group_patients": int(min_patients),
        "metadata": dict(metadata or {}),
        "rows": suppressed,
    }
    output_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return output_path
