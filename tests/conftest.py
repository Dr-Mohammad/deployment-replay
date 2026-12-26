"""Shared test fixtures: tiny open-data-shaped SIVEP and CinC fixtures.

These are synthetic code fixtures, not clinical data.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

SIVEP_FLAG_COLUMNS: tuple[str, ...] = (
    "SATURACAO",
    "DESC_RESP",
    "DISPNEIA",
    "FEBRE",
    "TOSSE",
    "GARGANTA",
    "DIARREIA",
    "VOMITO",
    "DOR_ABD",
    "FADIGA",
    "PERD_OLFT",
    "PERD_PALA",
    "CARDIOPATI",
    "HEMATOLOGI",
    "SIND_DOWN",
    "HEPATICA",
    "ASMA",
    "DIABETES",
    "NEUROLOGIC",
    "PNEUMOPATI",
    "IMUNODEPRE",
    "RENAL",
    "OBESIDADE",
    "VACINA_COV",
)

SIVEP_RAW_COLUMNS: tuple[str, ...] = (
    "NU_NOTIFIC",
    "DT_NOTIFIC",
    "DT_DIGITA",
    "DT_SIN_PRI",
    "DT_INTERNA",
    "DT_COLETA",
    "DT_RAIOX",
    "DT_TOMO",
    "EVOLUCAO",
    "DT_ENCERRA",
    "DT_EVOLUCA",
    "CLASSI_FIN",
    "CRITERIO",
    "UTI",
    "DT_ENTUTI",
    "DT_SAIDUTI",
    "SUPORT_VEN",
    "ANTIVIRAL",
    "RAIOX_RES",
    "TOMO_RES",
    "PCR_RESUL",
    "ID_UNIDADE",
    "CO_UNI_NOT",
    "NU_IDADE_N",
    "TP_IDADE",
    "CS_SEXO",
    *SIVEP_FLAG_COLUMNS,
)

def _fmt(value: dt.date | None) -> str | None:
    if value is None:
        return None
    return value.strftime("%d/%m/%Y")


def make_sivep_raw(
    n_hospitals: int = 4,
    records_per_hospital: int = 8,
    seed: int = 7,
    admission_start: dt.date = dt.date(2022, 1, 10),
    admission_days: int = 300,
    known_outcome_fraction: float = 1.0,
    include_minor: bool = False,
) -> pl.DataFrame:
    """Build a tiny SIVEP-shaped raw DataFrame with candidate columns."""
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    record_counter = 0
    for hospital_index in range(n_hospitals):
        hospital_id = f"71{hospital_index + 1:05d}"  # CNES-style facility code
        for _ in range(records_per_hospital):
            record_counter += 1
            admission = admission_start + dt.timedelta(days=int(rng.integers(0, admission_days)))
            onset = admission - dt.timedelta(days=int(rng.integers(0, 6)))
            sample_offset = int(rng.integers(-1, 3))
            sample_date = (
                admission + dt.timedelta(days=sample_offset) if rng.random() < 0.8 else None
            )
            xray_offset = int(rng.integers(-1, 3))
            xray_date = (
                admission + dt.timedelta(days=xray_offset) if rng.random() < 0.6 else None
            )
            tomo_date = (
                admission + dt.timedelta(days=int(rng.integers(-1, 3)))
                if rng.random() < 0.2
                else None
            )
            age = int(rng.integers(18, 91))
            if include_minor and record_counter == 1:
                age = 15
            outcome_roll = rng.random()
            if outcome_roll < known_outcome_fraction * 0.75:
                outcome = 1
            elif outcome_roll < known_outcome_fraction:
                outcome = 2
            else:
                outcome = 9
            row: dict[str, Any] = {
                "NU_NOTIFIC": str(100000 + record_counter),
                "DT_NOTIFIC": _fmt(admission + dt.timedelta(days=1)),
                "DT_DIGITA": _fmt(admission + dt.timedelta(days=1)),
                "DT_SIN_PRI": _fmt(onset),
                "DT_INTERNA": _fmt(admission),
                "DT_COLETA": _fmt(sample_date),
                "DT_RAIOX": _fmt(xray_date),
                "DT_TOMO": _fmt(tomo_date),
                "EVOLUCAO": str(outcome),
                "DT_ENCERRA": _fmt(admission + dt.timedelta(days=10)),
                "DT_EVOLUCA": _fmt(admission + dt.timedelta(days=1)),
                "DT_OBITO": _fmt(admission + dt.timedelta(days=9)) if outcome == 2 else None,
                "CLASSI_FIN": str(int(rng.integers(1, 6))),
                "CRITERIO": str(int(rng.integers(1, 4))),
                "UTI": str(int(rng.choice([1, 2]))),
                "DT_ENTUTI": _fmt(admission + dt.timedelta(days=2)),
                "DT_SAIDUTI": _fmt(admission + dt.timedelta(days=5)),
                "SUPORT_VEN": str(int(rng.choice([1, 2]))),
                "ANTIVIRAL": str(int(rng.choice([1, 2]))),
                "RAIOX_RES": str(int(rng.choice([1, 2, 3]))),
                "PCR_RESUL": str(int(rng.choice([1, 2, 3]))),
                "TOMO_RES": str(int(rng.choice([1, 2, 3]))),
                "ID_UNIDADE": f"UNIDADE {hospital_index + 1}",
                "CO_UNI_NOT": hospital_id,
                "NU_IDADE_N": str(age),
                "TP_IDADE": "3",
                "CS_SEXO": str(rng.choice(["M", "F"])),
            }
            for flag in SIVEP_FLAG_COLUMNS:
                roll = rng.random()
                if roll < 0.15:
                    row[flag] = "9"
                elif roll < 0.55:
                    row[flag] = "1"
                else:
                    row[flag] = "2"
            rows.append(row)
    return pl.DataFrame(rows).select(list(SIVEP_RAW_COLUMNS))


def write_sivep_csv(
    tmp_path: Path, raw: pl.DataFrame, dictionary: bool = True
) -> tuple[Path, Path | None]:
    raw_dir = tmp_path / "sivep"
    raw_dir.mkdir(parents=True, exist_ok=True)
    raw.write_csv(raw_dir / "INFLUD22-23.csv")
    dictionary_path: Path | None = None
    if dictionary:
        dictionary_path = raw_dir.parent / "sivep_dictionary.csv"
        dictionary_path.write_text(
            "column\n" + "\n".join(raw.columns), encoding="utf-8"
        )
    return raw_dir, dictionary_path


def make_cinc_psv(
    n_records: int = 4,
    n_hours: int = 12,
    seed: int = 11,
    sepsis_records: int = 1,
) -> pl.DataFrame:
    """Build one CinC-style .psv table (multiple records concatenated by caller)."""
    rng = np.random.default_rng(seed)
    rows: list[dict[str, Any]] = []
    for record_index in range(n_records):
        age = float(rng.integers(30, 90))
        gender = float(record_index % 2)
        for hour in range(1, n_hours + 1):
            hr = 80.0 + 5.0 * rng.normal()
            sbp = 120.0 + 8.0 * rng.normal()
            creat = 1.0 + 0.2 * rng.normal()
            label = 1 if (record_index < sepsis_records and hour >= n_hours - 1) else 0
            rows.append(
                {
                    "HR": round(hr, 3),
                    "O2Sat": round(float(np.clip(97 + rng.normal(), 85, 100)), 3),
                    "Temp": round(37.0 + 0.4 * rng.normal(), 3),
                    "SBP": round(sbp, 3),
                    "MAP": round(85.0 + 5.0 * rng.normal(), 3),
                    "DBP": round(60.0 + 4.0 * rng.normal(), 3),
                    "Resp": round(16.0 + 2.0 * rng.normal(), 3),
                    "EtCO2": "",
                    "BaseExcess": "",
                    "HCO3": "",
                    "FiO2": "",
                    "pH": "",
                    "PaCO2": "",
                    "SaO2": "",
                    "AST": "",
                    "BUN": "",
                    "Alkalinephos": "",
                    "Calcium": "",
                    "Chloride": "",
                    "Creatinine": round(creat, 3) if hour % 3 == 0 else "",
                    "Bilirubin_direct": "",
                    "Bilirubin_total": "",
                    "Lactate": round(1.5 + 0.4 * rng.normal(), 3) if hour % 4 == 0 else "",
                    "Magnesium": "",
                    "Phosphate": "",
                    "Potassium": "",
                    "TroponinI": "",
                    "Hct": "",
                    "Hgb": "",
                    "PTT": "",
                    "WBC": round(10.0 + 2.0 * rng.normal(), 3) if hour % 5 == 0 else "",
                    "Fibrinogen": "",
                    "Platelets": "",
                    "Age": age,
                    "Gender": gender,
                    "Unit1": 1.0,
                    "Unit2": 0.0,
                    "HospAdmTime": -24.0,
                    "ICULOS": float(hour),
                    "SepsisLabel": float(label),
                }
            )
    return pl.DataFrame(rows)


def write_cinc_dir(
    tmp_path: Path,
    records_per_system: int = 4,
    n_hours: int = 12,
    seed: int = 11,
) -> Path:
    raw_dir = tmp_path / "cinc2019"
    for system_offset, system in enumerate(("A", "B")):
        system_dir = raw_dir / f"training_set{system}"
        system_dir.mkdir(parents=True, exist_ok=True)
        for record_index in range(records_per_system):
            table = make_cinc_psv(
                n_records=1,
                n_hours=n_hours,
                seed=seed + 100 * system_offset + record_index,
                sepsis_records=1 if record_index == 0 else 0,
            )
            table.write_csv(
                system_dir / f"p{system.lower()}{record_index:04d}.psv", separator="|"
            )
    return raw_dir


@pytest.fixture
def sivep_builder():
    return make_sivep_raw


@pytest.fixture
def sivep_writer():
    return write_sivep_csv


@pytest.fixture
def cinc_dir_builder():
    return write_cinc_dir
