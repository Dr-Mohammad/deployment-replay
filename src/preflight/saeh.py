"""Hospital discharges of the Mexican Ministry of Health (SAEH, DGIS open data, 2023-2025).

Column names and codes follow the published dictionary
(``ssa_Descriptores_Bases_de_Datos_EGRESOS_2023_2025.xlsx``) and code lists. The loader was
written before any record file was opened: a file that does not match them raises an error.

``load_discharges(outcomes=False)`` never reads the discharge date or the reason for
discharge, so hospitals can be counted before any outcome is seen.
"""

from __future__ import annotations

import datetime as dt
import io
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

BASE_COLUMNS = ("CLUES", "INGRE", "TUHPSIQ", "CVEEDAD", "EDAD", "SEXO", "TIPSERV",
                "SERVICIOINGRE", "PROCED", "DIAG_INI")
OUTCOME_COLUMNS = ("EGRESO", "MOTEGRE")
DATE_FORMATS = ("%Y-%m-%d", "%d/%m/%Y", "%m/%d/%Y")
MIN_DATE_SHARE = 0.99
TRAIN_WINDOW = (dt.date(2023, 1, 1), dt.date(2023, 12, 31))
STREAM_WINDOW = (dt.date(2024, 1, 1), dt.date(2025, 6, 30))
COUNT_WINDOW = (dt.date(2024, 1, 1), dt.date(2024, 12, 31))
MIN_ADMISSIONS = 300
TRAIN_FRACTION = 0.30
LONG_STAY_DAYS = 7
MIN_CATEGORY = 1000
DEATH, UNKNOWN_REASON = "5", ("9", "")
ORIGINS = {"1": "outpatient", "2": "emergency", "3": "referred"}
REGIONS = {
    "north": ("02", "03", "05", "08", "10", "19", "25", "26", "28"),
    "west_centre": ("01", "06", "11", "14", "16", "18", "22", "24", "32"),
    "centre": ("09", "13", "15", "17", "21", "29"),
    "south": ("04", "07", "12", "20", "23", "27", "30", "31"),
}


def read_code_list(path: Path) -> pl.DataFrame:
    """A DGIS code list: Latin-1 text with a header row.

    Fields are never quoted across lines, but names contain stray quote characters, so
    quotes are read as text; otherwise one of them swallows the rows up to the next.
    """
    text = path.read_bytes().decode("latin-1")
    header = text.split("\n", 1)[0]
    separator = max(",;|\t", key=header.count)
    return pl.read_csv(text.encode("utf-8"), separator=separator, infer_schema=False,
                       truncate_ragged_lines=True, quote_char=None)


def link_facilities(facilities: pl.DataFrame) -> dict[str, str]:
    """Map every facility code to one name per hospital.

    Facilities that moved to another institution got a new code (``CLUES ANTERIOR`` holds
    the old one). Codes joined by any chain of renamings form one hospital, so that a
    hospital cannot train a model under one code and be evaluated under another.
    """
    parent: dict[str, str] = {}

    def root(code: str) -> str:
        parent.setdefault(code, code)
        while parent[code] != code:
            parent[code] = parent[parent[code]]
            code = parent[code]
        return code

    for new, old in facilities.select("CLUES", "CLUES ANTERIOR").iter_rows():
        if new and old:
            a, b = sorted((root(new.strip().upper()), root(old.strip().upper())))
            parent[b] = a
    return {code: root(code) for code in parent}


def _parse_date(frame: pl.DataFrame, column: str) -> pl.Series:
    text = frame[column].str.strip_chars().str.slice(0, 10)
    filled = int((text.fill_null("") != "").sum())
    for fmt in DATE_FORMATS:
        parsed = text.str.to_date(fmt, strict=False)
        if filled and parsed.count() >= MIN_DATE_SHARE * filled:
            return parsed
    raise ValueError(f"{column} matches none of the expected date formats")


def read_record_file(path: Path, outcomes: bool) -> pl.DataFrame:
    """Read the discharge table of one yearly archive, only the columns that are needed."""
    wanted = [*BASE_COLUMNS, *(OUTCOME_COLUMNS if outcomes else ())]
    with zipfile.ZipFile(path) as archive:
        for name in archive.namelist():
            if not name.lower().endswith((".csv", ".txt")):
                continue
            with archive.open(name) as handle:
                header = handle.readline().decode("latin-1").lstrip("\ufeffï»¿").strip()
            separator = max(",;|\t", key=header.count)
            columns = [c.strip().strip('"').upper() for c in header.split(separator)]
            if not {*BASE_COLUMNS, *OUTCOME_COLUMNS} <= set(columns):
                continue
            frame = pl.read_csv(
                io.BytesIO(archive.read(name)), separator=separator, infer_schema=False,
                encoding="utf8-lossy", has_header=False, skip_rows=1, new_columns=columns,
                columns=[columns.index(c) for c in wanted])
            frame = frame.select(wanted).with_columns(pl.all().str.strip_chars())
            dates = [c for c in ("INGRE", "EGRESO") if c in wanted]
            return frame.with_columns(_parse_date(frame, c).alias(c) for c in dates)
    raise ValueError(f"no table with the documented columns in {path.name}")


def load_discharges(
    paths: Sequence[Path], links: dict[str, str], outcomes: bool, seed: int
) -> pl.DataFrame:
    """Cohort of adult admissions, in admission order within each hospital.

    Excluded: under 18, short-stay service, psychiatric units, pregnancy, birth and
    contraception (initial diagnosis in chapter O or Z30-Z39), and rows without a valid
    admission date or hospital. Admissions on one day are put in a random order.
    """
    raw = pl.concat([read_record_file(p, outcomes) for p in paths])
    order = np.random.default_rng([seed, 1]).permutation(raw.height)
    code = pl.col("DIAG_INI").fill_null("").str.to_uppercase().str.replace_all(r"[^A-Z0-9]", "")
    clues = pl.col("CLUES").str.to_uppercase()
    frame = raw.with_columns(
        pl.Series("tie", order),
        clues.replace_strict(links, default=clues, return_dtype=pl.String).alias("hospital_id"),
        code.str.slice(0, 3).alias("icd3"),
        pl.col("EDAD").cast(pl.Float64, strict=False).alias("age"),
    ).filter(
        (pl.col("CLUES").fill_null("") != "")
        & pl.col("INGRE").is_between(TRAIN_WINDOW[0], STREAM_WINDOW[1])
        & (pl.col("TIPSERV") == "1")
        & (pl.col("CVEEDAD") == "5")
        & pl.col("age").is_between(18, 120)
        & ~pl.col("TUHPSIQ").fill_null("").is_in(["1", "2", "3"])
        & ~pl.col("icd3").str.starts_with("O")
        & ~pl.col("icd3").str.contains(r"^Z3")
    ).sort("hospital_id", "INGRE", "tie")
    columns = [
        pl.int_range(pl.len()).alias("record_id"),
        "hospital_id",
        pl.col("CLUES").str.to_uppercase().alias("clues"),
        pl.col("INGRE").alias("admission_date"),
        "age",
        pl.when(pl.col("SEXO") == "1").then(1.0).when(pl.col("SEXO") == "2").then(0.0)
        .alias("male"),
        "icd3",
        pl.col("SERVICIOINGRE").fill_null("999").alias("service"),
        pl.col("PROCED").replace_strict(ORIGINS, default="other", return_dtype=pl.String)
        .alias("origin"),
    ]
    if outcomes:
        reason = pl.col("MOTEGRE").fill_null("")
        stay = (pl.col("EGRESO") - pl.col("INGRE")).dt.total_days()
        columns += [
            pl.when(~reason.is_in(UNKNOWN_REASON)).then((reason == DEATH).cast(pl.Float64))
            .alias("death"),
            pl.when(stay >= 0).then((stay >= LONG_STAY_DAYS).cast(pl.Float64))
            .alias("long_stay"),
        ]
    return frame.select(columns)


@dataclass(frozen=True)
class HospitalSplit:
    """Hospitals whose 2023 patients train the models, and hospitals that get certificates."""

    train: tuple[str, ...]
    certificate: tuple[str, ...]


def split_hospitals(cohort: pl.DataFrame, seed: int) -> HospitalSplit:
    """Label-free: hospitals with enough 2024 admissions are split; the rest join training."""
    counts = cohort.group_by("hospital_id").agg(
        pl.col("admission_date").is_between(*COUNT_WINDOW).sum().alias("n")).sort("hospital_id")
    large = counts.filter(pl.col("n") >= MIN_ADMISSIONS)["hospital_id"].to_list()
    small = counts.filter(pl.col("n") < MIN_ADMISSIONS)["hospital_id"].to_list()
    order = np.random.default_rng([seed, 2]).permutation(len(large))
    cut = int(round(TRAIN_FRACTION * len(large)))
    return HospitalSplit(tuple(sorted(small + [large[i] for i in order[:cut]])),
                         tuple(sorted(large[i] for i in order[cut:])))


class FeatureBuilder:
    """Predictors known at admission; frequent categories are chosen on training rows only."""

    def __init__(self, chapters: dict[str, str]) -> None:
        self.chapters = chapters
        self.levels: dict[str, list[str]] = {}

    def _categories(self, frame: pl.DataFrame) -> pl.DataFrame:
        return frame.with_columns(pl.col("icd3").replace_strict(
            self.chapters, default="none", return_dtype=pl.String).alias("chapter"))

    def fit(self, train: pl.DataFrame) -> FeatureBuilder:
        frame = self._categories(train)
        for column, least in (("chapter", 1), ("icd3", MIN_CATEGORY), ("service", MIN_CATEGORY),
                              ("origin", 1)):
            counts = frame[column].value_counts().filter(pl.col("count") >= least)
            self.levels[column] = sorted(counts[column].to_list())
        return self

    def transform(self, frame: pl.DataFrame) -> pl.DataFrame:
        if not self.levels:
            raise RuntimeError("fit the feature builder first")
        table = self._categories(frame)
        month = 2 * np.pi * pl.col("admission_date").dt.month() / 12
        flags = [(pl.col(c) == level).cast(pl.Float64).alias(f"{c}_{level}")
                 for c, levels in self.levels.items() for level in levels]
        return table.select(
            "record_id", "age", "male", month.sin().alias("month_sin"),
            month.cos().alias("month_cos"),
            (pl.col("admission_date").dt.weekday() >= 6).cast(pl.Float64).alias("weekend"),
            *flags)


def chapter_map(icd: pl.DataFrame) -> dict[str, str]:
    """Three-character ICD-10 category to chapter."""
    rows = icd.select(pl.col("CLAVE").str.slice(0, 3), "CLAVE_CAPITULO").drop_nulls().unique(
        subset="CLAVE", keep="first", maintain_order=True)
    return dict(rows.iter_rows())


def hospital_regions(facilities: pl.DataFrame, links: dict[str, str]) -> dict[str, str]:
    """Region of each hospital; used to group hospitals, never as a predictor."""
    region = {state: name for name, states in REGIONS.items() for state in states}
    pairs = facilities.select("CLUES", "CLAVE DE LA ENTIDAD").iter_rows()
    return {links.get(c, c): region[s.zfill(2)] for c, s in pairs if s and s.zfill(2) in region}
