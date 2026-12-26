"""Open-data adapters: SIVEP-Gripe (T1), CinC 2019 (T2).

Only open-access sources are supported (OSF j254u):

* SIVEP-Gripe SRAG 2021-2023 (OpenDATASUS, Brazil Ministry of Health) for the
  primary hospital-level study (T1);
* PhysioNet/CinC Challenge 2019 systems A and B for the secondary time-series
  study (T2).

SIVEP column names in the project protocol are candidates, not facts. The adapter
therefore resolves candidate columns and verifies them against the data
dictionary before a real SIVEP run; a mismatch stops at Gate G0.
"""

from __future__ import annotations

import datetime as _dt
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import polars as pl


class GateG0Error(RuntimeError):
    """Raised when SIVEP columns cannot be verified against the dictionary."""


# ---------------------------------------------------------------------------
# SIVEP-Gripe (SRAG) adapter
# ---------------------------------------------------------------------------

# Candidate source columns grouped by canonical role. Every candidate is
# checked against the dictionary before use; the first present candidate wins.
SIVEP_COLUMN_CANDIDATES: dict[str, tuple[str, ...]] = {
    "hospital_id": ("CO_UNI_NOT", "ID_UNIDADE"),
    "facility_name": ("ID_UNIDADE",),
    "admission_unit": (
        "ID_UNIDADE_INTERNA",
        "CO_UNI_INTERNA",
        "CO_UNI_ATEND",
    ),
    "outcome": ("EVOLUCAO",),
    "onset_date": ("DT_SIN_PRI",),
    "admission_date": ("DT_INTERNA",),
    "sample_date": ("DT_COLETA",),
    "xray_date": ("DT_RAIOX",),
    "tomo_date": ("DT_TOMO",),
    "age_value": ("NU_IDADE_N",),
    "age_unit": ("TP_IDADE",),
    "sex": ("CS_SEXO",),
    # SATURACAO in the official dictionary is a 1/2/9 flag for SpO2 < 95%,
    # not a continuous saturation reading.
    "saturacao": ("SATURACAO",),
    "desc_resp": ("DESC_RESP",),
    "dispneia": ("DISPNEIA",),
    "febre": ("FEBRE",),
    "tosse": ("TOSSE",),
    "garganta": ("GARGANTA",),
    "diarreia": ("DIARREIA",),
    "vomito": ("VOMITO",),
    "dor_abd": ("DOR_ABD", "DOR_ABDOMINAL"),
    "fadiga": ("FADIGA",),
    "perd_olft": ("PERD_OLFT", "PERDA_OLFATO"),
    "perd_pala": ("PERD_PALA", "PERDA_PALADAR"),
    "cardiopati": ("CARDIOPATI",),
    "hematologi": ("HEMATOLOGI",),
    "sind_down": ("SIND_DOWN", "SINDROME_DOWN"),
    "hepatica": ("HEPATICA",),
    "asma": ("ASMA",),
    "diabetes": ("DIABETES",),
    "neurologic": ("NEUROLOGIC",),
    "pneumopati": ("PNEUMOPATI",),
    "imunodepre": ("IMUNODEPRE",),
    "renal": ("RENAL",),
    "obesidade": ("OBESIDADE",),
    "vacina_cov": ("VACINA_COV", "VACINA_COVID", "VACINA"),
}

# Fields explicitly excluded from every model/forecaster input because they
# are recorded after admission or identify the notification rather than care.
# Verified against the official SIVEP-Gripe dictionary (19/09/2022).
SIVEP_NEVER_INPUTS: tuple[str, ...] = (
    "NU_NOTIFIC",
    "DT_NOTIFIC",
    "DT_DIGITA",
    "DT_ENCERRA",
    "DT_EVOLUCA",
    "DT_ALTA",
    "DT_OBITO",
    "EVOLUCAO",
    "CLASSI_FIN",
    "CLASSI_OUT",
    "CRITERIO",
    "UTI",
    "DT_ENTUTI",
    "DT_SAIDUTI",
    "SUPORT_VEN",
    "ANTIVIRAL",
    "TP_ANTIVIR",
    "OUT_ANTIV",
    "DT_ANTIVIR",
    "RAIOX_RES",
    "TOMO_RES",
    "PCR_RESUL",
    "PCR_SARS2",
    "DT_PCR",
    "PCR_CT",
    "DT_RES_AN",
    "RES_AN",
    "DT_CO_SOR",
    "DT_RES",
    "DT_TRT_COV",
    "TRAT_COV",
)

# Phase 3 design D1 (task T3, 48 h landmark) only. These dates are read only when
# ``load_sivep_tables(landmark_dates=True)``; T1 never sees them. ``outcome_date``
# defines the landmark cohort and is never a model or forecaster input.
SIVEP_LANDMARK_DATES: dict[str, str] = {
    "outcome_date": "DT_EVOLUCA",
    "icu_date": "DT_ENTUTI",
    "antiviral_date": "DT_ANTIVIR",
    "pcr_date": "DT_PCR",
    "antigen_date": "DT_RES_AN",
}

SIVEP_COMORBIDITY_FIELDS: tuple[str, ...] = (
    "cardiopati",
    "hematologi",
    "sind_down",
    "hepatica",
    "asma",
    "diabetes",
    "neurologic",
    "pneumopati",
    "imunodepre",
    "renal",
    "obesidade",
)
SIVEP_SYMPTOM_FIELDS: tuple[str, ...] = (
    "febre",
    "tosse",
    "garganta",
    "dispneia",
    "desc_resp",
    "saturacao",
    "diarreia",
    "vomito",
    "dor_abd",
    "fadiga",
    "perd_olft",
    "perd_pala",
)
SIVEP_CLINICAL_FIELDS: tuple[str, ...] = (
    "age_years",
    "sex_male",
    *SIVEP_COMORBIDITY_FIELDS,
    *SIVEP_SYMPTOM_FIELDS,
)

SIVEP_DATE_COLUMNS: tuple[str, ...] = (
    "admission_date",
    "onset_date",
    "sample_date",
    "xray_date",
    "tomo_date",
)
SIVEP_RECORD_COLUMNS: tuple[str, ...] = (
    "record_id",
    "hospital_id",
    "facility_name",
    "admission_unit",
    "outcome_code",
    "y_t1",
    "outcome_known",
    "age_years",
    "sex",
    "sex_male",
    *SIVEP_COMORBIDITY_FIELDS,
    *SIVEP_SYMPTOM_FIELDS,
    "vacina_cov",
    *SIVEP_DATE_COLUMNS,
)

_SIVEP_FLAG_FIELDS: tuple[str, ...] = (
    *SIVEP_SYMPTOM_FIELDS,
    *SIVEP_COMORBIDITY_FIELDS,
    "vacina_cov",
)

@dataclass(frozen=True)
class SIVEPTables:
    """Canonical SIVEP records plus dictionary-verification metadata."""

    records: pl.DataFrame
    column_map: dict[str, str]
    dictionary_verified: bool
    dictionary_mismatches: tuple[str, ...]


def _upper_lookup(columns: list[str] | tuple[str, ...]) -> dict[str, str]:
    return {str(column).strip().upper(): str(column) for column in columns}


def _dictionary_tokens(path: str | Path) -> set[str]:
    """Extract column-name tokens from a dictionary file (CSV/TSV/TXT/JSON)."""
    dictionary_path = Path(path)
    if not dictionary_path.exists():
        raise GateG0Error(f"SIVEP dictionary not found: {dictionary_path}")
    suffix = dictionary_path.suffix.lower()
    tokens: set[str] = set()
    if suffix == ".json":
        payload = json.loads(dictionary_path.read_text(encoding="utf-8"))
        stack: list[Any] = [payload]
        while stack:
            item = stack.pop()
            if isinstance(item, dict):
                stack.extend(item.keys())
                stack.extend(item.values())
            elif isinstance(item, list):
                stack.extend(item)
            elif isinstance(item, str):
                tokens.add(item.strip().upper())
        return tokens
    text = dictionary_path.read_text(encoding="utf-8", errors="replace")
    for token in re.split(r"[\s,;|\t\"']+", text):
        cleaned = token.strip().upper()
        if cleaned:
            tokens.add(cleaned)
    return tokens


def verify_sivep_dictionary(
    data_columns: list[str] | tuple[str, ...],
    dictionary_tokens: set[str] | list[str] | tuple[str, ...],
    column_map: dict[str, str] | None = None,
) -> tuple[dict[str, str], list[str]]:
    """Resolve candidate SIVEP columns and verify each against the dictionary.

    Returns ``(resolved_map, mismatches)``. ``mismatches`` lists candidate
    columns that are absent from the dictionary; a non-empty list must stop a
    real run at Gate G0.
    """
    lookup = _upper_lookup(data_columns)
    dictionary = {str(token).strip().upper() for token in dictionary_tokens}
    resolved: dict[str, str] = {}
    mismatches: list[str] = []
    for role, candidates in SIVEP_COLUMN_CANDIDATES.items():
        chosen: str | None = None
        if column_map is not None and role in column_map:
            override = str(column_map[role])
            actual = lookup.get(override.strip().upper())
            if actual is None:
                mismatches.append(f"{role}: override {override!r} not in data")
                continue
            chosen = actual
        else:
            for candidate in candidates:
                actual = lookup.get(candidate.upper())
                if actual is not None:
                    chosen = actual
                    break
        if chosen is None:
            if role in ("admission_unit", "facility_name", "vacina_cov"):
                continue  # optional fields
            mismatches.append(f"{role}: none of {candidates} found in data")
            continue
        if dictionary and chosen.upper() not in dictionary:
            mismatches.append(f"{role}: {chosen!r} not in dictionary")
            continue
        resolved[role] = chosen
    return resolved, mismatches


def _parse_sivep_date(column: str, alias: str | None = None) -> pl.Expr:
    text = pl.col(column).cast(pl.String, strict=False).str.strip_chars()
    return (
        pl.when(text.is_null() | (text == ""))
        .then(None)
        .otherwise(
            pl.coalesce(
                [
                    text.str.strptime(pl.Date, "%d/%m/%Y", strict=False),
                    text.str.strptime(pl.Date, "%Y-%m-%d", strict=False),
                    text.str.slice(0, 10).str.strptime(pl.Date, "%Y-%m-%d", strict=False),
                ]
            )
        )
        .alias(alias or column)
    )


def _parse_sivep_flag(column: str, alias: str | None = None) -> pl.Expr:
    text = pl.col(column).cast(pl.String, strict=False).str.strip_chars().str.to_lowercase()
    numeric = pl.col(column).cast(pl.Float64, strict=False)
    return (
        pl.when(text.is_in(["1", "1.0", "sim", "yes", "true"]))
        .then(1.0)
        .when(text.is_in(["2", "2.0", "não", "nao", "no", "false"]))
        .then(0.0)
        .when(numeric.is_not_null() & numeric.is_finite())
        .then(
            pl.when(numeric == 1.0)
            .then(1.0)
            .when(numeric == 2.0)
            .then(0.0)
            .otherwise(None)
        )
        .otherwise(None)
        .alias(alias or column)
    )


def _parse_sivep_sex(column: str) -> pl.Expr:
    text = pl.col(column).cast(pl.String, strict=False).str.strip_chars().str.to_uppercase()
    return (
        pl.when(text.is_in(["M", "MALE", "1"]))
        .then(pl.lit("M"))
        .when(text.is_in(["F", "FEMALE", "0", "2"]))
        .then(pl.lit("F"))
        .otherwise(pl.lit(None, dtype=pl.String))
        .alias("sex")
    )


def _parse_sivep_age(value_col: str, unit_col: str | None) -> pl.Expr:
    value = pl.col(value_col).cast(pl.Float64, strict=False)
    if unit_col is None:
        # Without a unit code assume years when plausibly adult, else days.
        return (
            pl.when(value.is_null() | ~value.is_finite() | (value <= 0))
            .then(None)
            .when(value > 130.0)
            .then(value / 365.25)
            .otherwise(value)
            .alias("age_years")
        )
    unit = pl.col(unit_col).cast(pl.String, strict=False).str.strip_chars().str.to_lowercase()
    return (
        pl.when(value.is_null() | ~value.is_finite() | (value <= 0))
        .then(None)
        .when(unit.is_in(["1", "1.0", "d", "dia", "dias", "day", "days"]))
        .then(value / 365.25)
        .when(unit.is_in(["2", "2.0", "m", "mes", "meses", "month", "months"]))
        .then(value / 12.0)
        .otherwise(value)
        .alias("age_years")
    )


def canonicalise_sivep(
    raw: pl.DataFrame,
    column_map: dict[str, str],
) -> pl.DataFrame:
    """Convert raw SIVEP rows into the canonical admission-time record table.

    Only fields allowed as admission-time inputs are carried forward. Never-input
    fields (ICU, ventilation, antiviral, final classification, outcome/closure
    and notification dates) are dropped here so they cannot leak into features.
    """
    if raw.is_empty():
        return pl.DataFrame(schema={"record_id": pl.Int64})
    required = ("hospital_id", "outcome", "admission_date", "age_value", "sex")
    missing_roles = [role for role in required if role not in column_map]
    if missing_roles:
        raise GateG0Error(f"SIVEP column map missing required roles: {missing_roles}")

    expressions: list[pl.Expr] = [
        pl.int_range(0, pl.len(), dtype=pl.Int64).alias("record_id"),
        pl.col(column_map["hospital_id"]).cast(pl.String, strict=False).str.strip_chars().alias(
            "hospital_id"
        ),
        _parse_sivep_date(column_map["admission_date"], "admission_date"),
    ]
    if "facility_name" in column_map:
        expressions.append(
            pl.col(column_map["facility_name"])
            .cast(pl.String, strict=False)
            .str.strip_chars()
            .alias("facility_name")
        )
    else:
        expressions.append(pl.lit(None, dtype=pl.String).alias("facility_name"))
    if "admission_unit" in column_map:
        expressions.append(
            pl.col(column_map["admission_unit"])
            .cast(pl.String, strict=False)
            .str.strip_chars()
            .alias("admission_unit")
        )
    else:
        expressions.append(pl.lit(None, dtype=pl.String).alias("admission_unit"))
    for role in ("onset_date", "sample_date", "xray_date", "tomo_date"):
        if role in column_map:
            expressions.append(_parse_sivep_date(column_map[role], role))
        else:
            expressions.append(pl.lit(None, dtype=pl.Date).alias(role))
    expressions.append(
        pl.col(column_map["outcome"]).cast(pl.String, strict=False).str.strip_chars().alias(
            "_outcome_text"
        )
    )
    expressions.append(_parse_sivep_age(column_map["age_value"], column_map.get("age_unit")))
    expressions.append(_parse_sivep_sex(column_map["sex"]))
    for field in _SIVEP_FLAG_FIELDS:
        if field in column_map:
            expressions.append(_parse_sivep_flag(column_map[field], field))
        else:
            expressions.append(pl.lit(None, dtype=pl.Float64).alias(field))

    out = raw.select(expressions).with_columns(
        pl.when(pl.col("hospital_id") == "")
        .then(None)
        .otherwise(pl.col("hospital_id"))
        .alias("hospital_id"),
        pl.when(pl.col("facility_name") == "")
        .then(None)
        .otherwise(pl.col("facility_name"))
        .alias("facility_name"),
        pl.when(pl.col("sex") == "M")
        .then(1.0)
        .when(pl.col("sex") == "F")
        .then(0.0)
        .otherwise(None)
        .alias("sex_male"),
    )
    outcome_text = pl.col("_outcome_text").str.to_lowercase()
    outcome_code = (
        pl.when(outcome_text.is_in(["1", "1.0", "cura", "cure"]))
        .then(pl.lit(1, dtype=pl.Int64))
        .when(outcome_text.is_in(["2", "2.0", "óbito", "obito", "death", "died"]))
        .then(pl.lit(2, dtype=pl.Int64))
        .otherwise(pl.lit(None, dtype=pl.Int64))
        .alias("outcome_code")
    )
    out = out.with_columns(outcome_code).with_columns(
        pl.when(pl.col("outcome_code") == 1)
        .then(0)
        .when(pl.col("outcome_code") == 2)
        .then(1)
        .otherwise(None)
        .cast(pl.Int64)
        .alias("y_t1"),
        pl.col("outcome_code").is_not_null().alias("outcome_known"),
    )
    return out.select(list(SIVEP_RECORD_COLUMNS)).sort("record_id")


def _sivep_csv_files(raw_dir: str | Path) -> list[Path]:
    directory = Path(raw_dir)
    if not directory.exists():
        return []
    files = [
        path
        for path in sorted(directory.glob("*.csv"))
        if "dictionary" not in path.name.lower() and "dicionario" not in path.name.lower()
    ]
    return files


def has_sivep_data(raw_dir: str | Path) -> bool:
    """True when at least one SIVEP CSV is present in ``raw_dir``."""
    return len(_sivep_csv_files(raw_dir)) > 0


def _sivep_delimiter(path: str | Path) -> str:
    """Detect the SIVEP CSV delimiter from the header line."""
    with Path(path).open("r", encoding="latin1", errors="replace") as handle:
        header = handle.readline()
    return ";" if header.count(";") > header.count(",") else ","


def _sivep_header(path: str | Path) -> list[str]:
    """Read raw header names from one SIVEP CSV (latin-1, quoted)."""
    with Path(path).open("r", encoding="latin1", errors="replace") as handle:
        header = handle.readline()
    delimiter = _sivep_delimiter(path)
    return [column.strip().strip('"') for column in header.rstrip("\r\n").split(delimiter)]


def load_sivep_tables(
    raw_dir: str | Path,
    dictionary_path: str | Path | None = None,
    dictionary_tokens: set[str] | list[str] | tuple[str, ...] | None = None,
    column_map: dict[str, str] | None = None,
    require_dictionary: bool = True,
    landmark_dates: bool = False,
    admission_window: tuple[str, str] | None = None,
    label_free: bool = False,
) -> SIVEPTables:
    """Load SIVEP CSVs, verify columns against the dictionary and canonicalise.

    Real OpenDATASUS SRAG files are semicolon-separated latin-1 CSVs with 173
    columns and can exceed 1 GB each. Only the verified columns are projected
    and each file is canonicalised before concatenation, keeping memory small.

    ``admission_window`` (ISO start, end) drops rows admitted outside the window
    straight after reading, before any outcome field is parsed. ``landmark_dates``
    appends the D1 dates in ``SIVEP_LANDMARK_DATES`` (Phase 3 only).
    ``label_free`` never reads the outcome column (it is loaded as null), so
    ``outcome_known`` is False everywhere; used for counts before registration.
    """
    if label_free and landmark_dates:
        raise ValueError("label_free cannot load landmark dates (they include DT_EVOLUCA)")
    files = _sivep_csv_files(raw_dir)
    if not files:
        raise FileNotFoundError(f"No SIVEP CSV files found in {raw_dir}")
    headers = {path: _sivep_header(path) for path in files}
    data_columns = headers[files[0]]

    tokens: set[str] | None = None
    if dictionary_tokens is not None:
        tokens = {str(token).strip().upper() for token in dictionary_tokens}
    elif dictionary_path is not None:
        tokens = _dictionary_tokens(dictionary_path)
    if tokens is None and require_dictionary:
        raise GateG0Error(
            "SIVEP data dictionary not provided. Place the dictionary in data/raw/ and pass "
            "dictionary_path (or dictionary_tokens); stop at Gate G0 until columns are verified."
        )
    if tokens is not None:
        resolved, mismatches = verify_sivep_dictionary(data_columns, tokens, column_map)
    else:
        resolved, mismatches = verify_sivep_dictionary(
            data_columns, set(data_columns), column_map
        )
    if mismatches:
        raise GateG0Error(f"SIVEP dictionary/column mismatch at Gate G0: {mismatches}")

    extra = dict(SIVEP_LANDMARK_DATES) if landmark_dates else {}
    if tokens is not None:
        unverified = [c for c in extra.values() if c not in tokens]
        if unverified:
            raise GateG0Error(f"Landmark dates missing from dictionary: {unverified}")
    needed = sorted(
        {source.strip().upper() for source in resolved.values()} | set(extra.values())
    )
    outcome_source = resolved["outcome"].strip().upper()
    if label_free:
        needed = [column for column in needed if column != outcome_source]
    frames: list[pl.DataFrame] = []
    offset = 0
    for path in files:
        lookup = _upper_lookup(headers[path])
        missing = [column for column in needed if column not in lookup]
        if missing:
            raise GateG0Error(
                f"SIVEP file {path.name} is missing dictionary-verified columns: {missing}"
            )
        actual_columns = [lookup[column] for column in needed]
        raw = pl.read_csv(
            path,
            separator=_sivep_delimiter(path),
            encoding="latin1",
            columns=actual_columns,
            schema_overrides={column: pl.String for column in actual_columns},
            ignore_errors=True,
        )
        file_map = {role: lookup[source.strip().upper()] for role, source in resolved.items()}
        if label_free:
            raw = raw.with_columns(pl.lit(None, dtype=pl.String).alias(file_map["outcome"]))
        if admission_window is not None:
            admitted = _parse_sivep_date(file_map["admission_date"], "_admitted")
            raw = raw.filter(
                admitted.is_between(
                    _dt.date.fromisoformat(admission_window[0]),
                    _dt.date.fromisoformat(admission_window[1]),
                )
            )
        canonical = canonicalise_sivep(raw, file_map)
        if canonical.height == 0:
            continue
        if extra:
            # canonicalise_sivep keeps raw row order, so a horizontal join is safe.
            canonical = canonical.hstack(
                raw.select(
                    [_parse_sivep_date(lookup[col], role) for role, col in extra.items()]
                )
            )
        canonical = canonical.with_columns((pl.col("record_id") + offset).alias("record_id"))
        offset += canonical.height
        frames.append(canonical)
    if not frames:
        raise ValueError("No SIVEP rows loaded")
    records = (
        pl.concat(frames, how="vertical_relaxed").sort("record_id")
        if len(frames) > 1
        else frames[0]
    )
    return SIVEPTables(
        records=records,
        column_map=resolved,
        dictionary_verified=tokens is not None,
        dictionary_mismatches=tuple(mismatches),
    )


def sivep_gate_g0(
    records: pl.DataFrame,
    dictionary_verified: bool,
    portal_terms_allow_publication: bool | None = None,
    facility_ids: set[str] | list[str] | None = None,
    start_year: int = 2022,
    end_year: int = 2023,
) -> dict[str, Any]:
    """Compute Gate G0 metrics on canonical SIVEP records.

    G0 requires: hospital identifier populated for >=90% of in-window adult
    hospitalisations and referring to health facilities; known outcome >=70%;
    dictionary matches the columns used; portal terms allow publication with
    citation.
    """
    in_window = records.filter(
        (pl.col("age_years") >= 18.0)
        & pl.col("admission_date").is_not_null()
        & (pl.col("admission_date").dt.year() >= start_year)
        & (pl.col("admission_date").dt.year() <= end_year)
    )
    n_in_window = int(in_window.height)
    id_populated = (
        float(
            in_window.filter(pl.col("hospital_id").is_not_null() & (pl.col("hospital_id") != ""))
            .height
            / n_in_window
        )
        if n_in_window
        else 0.0
    )
    outcome_known = (
        float(in_window.filter(pl.col("outcome_known")).height / n_in_window)
        if n_in_window
        else 0.0
    )
    facility_share: float | None = None
    facility_method = "not_checked"
    with_id = in_window.filter(pl.col("hospital_id").is_not_null())
    if facility_ids is not None and n_in_window:
        registry = {str(v) for v in facility_ids}
        facility_share = (
            float(with_id.filter(pl.col("hospital_id").is_in(list(registry))).height
                  / max(with_id.height, 1))
            if with_id.height
            else 0.0
        )
        facility_method = "external_facility_registry"
    elif n_in_window:
        # The official dictionary defines CO_UNI_NOT as a CNES health-facility
        # code. The SRAG export strips leading zeros, so 2-7 numeric digits are
        # accepted; the facility name is also required to be populated.
        facility_share = (
            float(
                with_id.filter(
                    pl.col("hospital_id").str.contains(r"^\d{2,7}$")
                    & pl.col("facility_name").is_not_null()
                    & (pl.col("facility_name") != "")
                ).height
                / max(with_id.height, 1)
            )
            if with_id.height
            else 0.0
        )
        facility_method = "cnes_code_pattern_from_dictionary"
    facility_ok = facility_share is not None and facility_share >= 0.90
    portal_ok = portal_terms_allow_publication is True
    passed = bool(
        id_populated >= 0.90
        and outcome_known >= 0.70
        and dictionary_verified
        and facility_ok
        and portal_ok
    )
    return {
        "n_in_window_adult_hospitalisations": n_in_window,
        "hospital_id_populated_share": id_populated,
        "outcome_known_share": outcome_known,
        "facility_id_share": facility_share,
        "facility_check_method": facility_method,
        "dictionary_verified": bool(dictionary_verified),
        "portal_terms_allow_publication": portal_terms_allow_publication,
        "passed": passed,
        "checks": {
            "hospital_id_populated": id_populated >= 0.90,
            "outcome_known": outcome_known >= 0.70,
            "dictionary_matches": bool(dictionary_verified),
            "facility_identifiers": facility_ok,
            "portal_terms": portal_ok,
        },
    }


# ---------------------------------------------------------------------------
# PhysioNet/CinC Challenge 2019 adapter (T2)
# ---------------------------------------------------------------------------

CINC_CLINICAL_SERIES: tuple[str, ...] = (
    "hr",
    "o2sat",
    "temp",
    "sbp",
    "map",
    "dbp",
    "resp",
    "etco2",
)
CINC_LAB_SERIES: tuple[str, ...] = (
    "base_excess",
    "hco3",
    "fio2",
    "ph",
    "paco2",
    "sao2",
    "ast",
    "bun",
    "alkaline_phos",
    "calcium",
    "chloride",
    "creatinine",
    "bilirubin_direct",
    "bilirubin_total",
    "lactate",
    "magnesium",
    "phosphate",
    "potassium",
    "troponin_i",
    "hct",
    "hgb",
    "ptt",
    "wbc",
    "fibrinogen",
    "platelets",
)
CINC_RAW_COLUMN_MAP: dict[str, str] = {
    "HR": "hr",
    "O2Sat": "o2sat",
    "Temp": "temp",
    "SBP": "sbp",
    "MAP": "map",
    "DBP": "dbp",
    "Resp": "resp",
    "EtCO2": "etco2",
    "BaseExcess": "base_excess",
    "HCO3": "hco3",
    "FiO2": "fio2",
    "pH": "ph",
    "PaCO2": "paco2",
    "SaO2": "sao2",
    "AST": "ast",
    "BUN": "bun",
    "Alkalinephos": "alkaline_phos",
    "Calcium": "calcium",
    "Chloride": "chloride",
    "Creatinine": "creatinine",
    "Bilirubin_direct": "bilirubin_direct",
    "Bilirubin_total": "bilirubin_total",
    "Lactate": "lactate",
    "Magnesium": "magnesium",
    "Phosphate": "phosphate",
    "Potassium": "potassium",
    "TroponinI": "troponin_i",
    "Hct": "hct",
    "Hgb": "hgb",
    "PTT": "ptt",
    "WBC": "wbc",
    "Fibrinogen": "fibrinogen",
    "Platelets": "platelets",
    "Age": "age",
    "Gender": "gender",
    "Unit1": "unit1",
    "Unit2": "unit2",
    "HospAdmTime": "hosp_adm_time",
    "ICULOS": "iculos",
    "SepsisLabel": "sepsis_label",
}
CINC_VALUE_COLUMNS: tuple[str, ...] = (
    "hr",
    "o2sat",
    "temp",
    "sbp",
    "map",
    "dbp",
    "resp",
    "etco2",
    *CINC_LAB_SERIES,
    "age",
    "gender",
    "unit1",
    "unit2",
    "hosp_adm_time",
    "iculos",
    "sepsis_label",
)


@dataclass(frozen=True)
class CinCSystemTables:
    """Canonical CinC 2019 tables for one or both systems."""

    patients: pl.DataFrame
    timeseries: pl.DataFrame


def _find_cinc_system_dirs(raw_dir: str | Path) -> dict[str, Path]:
    directory = Path(raw_dir)
    if not directory.exists():
        return {}
    found: dict[str, Path] = {}
    for child in sorted(directory.iterdir()):
        if not child.is_dir():
            continue
        match = re.search(r"(?:set|system|training_set)[_\-\s]*([ab])$", child.name.lower())
        if match is None and child.name.lower() in {"a", "b"}:
            match = re.match(r"([ab])", child.name.lower())
        if match is not None:
            found[match.group(1).upper()] = child
    return found


def has_cinc2019_data(raw_dir: str | Path) -> bool:
    """True when CinC 2019 system directories with .psv files exist."""
    return len(_find_cinc_system_dirs(raw_dir)) > 0


def _read_cinc_psv(path: Path) -> pl.DataFrame:
    frame = pl.read_csv(path, separator="|", infer_schema_length=10_000)
    rename = {
        column: CINC_RAW_COLUMN_MAP[column]
        for column in frame.columns
        if column in CINC_RAW_COLUMN_MAP
    }
    frame = frame.rename(rename)
    for column in CINC_VALUE_COLUMNS:
        if column not in frame.columns:
            frame = frame.with_columns(pl.lit(None, dtype=pl.Float64).alias(column))
        else:
            frame = frame.with_columns(
                pl.col(column).cast(pl.Float64, strict=False).alias(column)
            )
    return frame


def load_cinc2019_tables(
    raw_dir: str | Path,
    systems: tuple[str, ...] = ("A", "B"),
) -> CinCSystemTables:
    """Load CinC 2019 system A/B .psv files into canonical tables.

    Each record is one patient stay; ``record_id`` is a deterministic integer
    and ``record_key`` preserves the source file stem for traceability only.
    ``hospitalid`` is the system label ("A" or "B"); there are only two systems,
    so results are reported without a population guarantee.
    """
    system_dirs = _find_cinc_system_dirs(raw_dir)
    if not system_dirs:
        raise FileNotFoundError(f"No CinC 2019 system directories found in {raw_dir}")
    patient_rows: list[dict[str, Any]] = []
    series_frames: list[pl.DataFrame] = []
    next_record = 0
    for system in systems:
        key = system.upper()
        if key not in system_dirs:
            raise FileNotFoundError(f"CinC 2019 system {key} directory not found in {raw_dir}")
        psv_files = sorted(system_dirs[key].glob("*.psv"))
        if not psv_files:
            raise FileNotFoundError(f"No .psv files in {system_dirs[key]}")
        for path in psv_files:
            frame = _read_cinc_psv(path)
            if frame.is_empty():
                continue
            n_rows = frame.height
            record_id = next_record
            next_record += 1
            if "iculos" in frame.columns and frame["iculos"].is_not_null().all():
                hours = frame["iculos"].cast(pl.Int64)
            else:
                hours = pl.int_range(1, n_rows + 1, dtype=pl.Int64)
            series = frame.with_columns(
                pl.lit(record_id, dtype=pl.Int64).alias("record_id"),
                pl.lit(key, dtype=pl.String).alias("hospitalid"),
                hours.alias("hour"),
                pl.col("sepsis_label").cast(pl.Int64, strict=False).alias("sepsis_label"),
            )
            keep = ["record_id", "hospitalid", "hour", *CINC_VALUE_COLUMNS]
            series_frames.append(series.select(keep).sort("hour"))
            age_series = frame["age"].drop_nulls()
            gender_series = frame["gender"].drop_nulls()
            age_value = float(age_series[0]) if age_series.len() > 0 else None
            gender_value = float(gender_series[0]) if gender_series.len() > 0 else None
            sepsis_hours = series.filter(pl.col("sepsis_label") == 1)["hour"].to_list()
            patient_rows.append(
                {
                    "record_id": record_id,
                    "record_key": path.stem,
                    "hospitalid": key,
                    "system": key,
                    "n_hours": int(n_rows),
                    "max_hour": int(hours.max()),
                    "age": age_value,
                    "sex_male": (
                        1.0 if gender_value == 1.0 else (0.0 if gender_value == 0.0 else None)
                    ),
                    "sepsis_onset_hour": int(sepsis_hours[0]) if sepsis_hours else None,
                    "has_sepsis_label": bool(frame["sepsis_label"].is_not_null().any()),
                }
            )
    if not series_frames:
        raise ValueError("No CinC 2019 rows loaded")
    timeseries = pl.concat(series_frames, how="vertical").sort(["record_id", "hour"])
    patients = pl.DataFrame(patient_rows).sort("record_id")
    return CinCSystemTables(patients=patients, timeseries=timeseries)


# ---------------------------------------------------------------------------
# MIMIC-IV demo adapter (tests only)
# ---------------------------------------------------------------------------


__all__ = [
    "CINC_CLINICAL_SERIES",
    "CINC_LAB_SERIES",
    "CinCSystemTables",
    "GateG0Error",
    "SIVEP_COLUMN_CANDIDATES",
    "SIVEP_COMORBIDITY_FIELDS",
    "SIVEP_DATE_COLUMNS",
    "SIVEP_NEVER_INPUTS",
    "SIVEP_RECORD_COLUMNS",
    "SIVEP_SYMPTOM_FIELDS",
    "SIVEPTables",
    "canonicalise_sivep",
    "has_cinc2019_data",
    "has_sivep_data",
    "load_cinc2019_tables",
    "load_sivep_tables",
    "sivep_gate_g0",
    "verify_sivep_dictionary",
]
