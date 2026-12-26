"""Mexican discharge loader and the registered replay analysis, on synthetic files only."""

from __future__ import annotations

import datetime as dt
import importlib.util
import json
import pickle
import zipfile
from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from preflight import replay_study as study
from preflight import saeh

ROOT = Path(__file__).resolve().parents[1]
FACILITIES = pl.DataFrame({
    "CLUES": ["ASIMB000001", "ASSSA000001", "ASSSA000002", "MNIMB000009"],
    "CLUES ANTERIOR": ["ASSSA000001", "ASSSA000001", "ASSSA000002", "MNSSA000009"],
    "CLAVE DE LA ENTIDAD": ["01", "01", "01", "16"],
})
HEADER = ["ID", "CLUES", "EGRESO", "INGRE", "DIAS_ESTA", "TUHPSIQ", "CVEEDAD", "EDAD", "SEXO",
          "TIPSERV", "SERVICIOINGRE", "PROCED", "MOTEGRE", "DIAG_INI", "AFECPRIN"]
GOOD = {"ID": "1", "CLUES": "ASSSA000001", "EGRESO": "2024-01-12", "INGRE": "2024-01-02",
        "DIAS_ESTA": "10", "TUHPSIQ": "-1", "CVEEDAD": "5", "EDAD": "60", "SEXO": "1",
        "TIPSERV": "1", "SERVICIOINGRE": "112", "PROCED": "2", "MOTEGRE": "2",
        "DIAG_INI": "J189", "AFECPRIN": "I219"}


def _archive(path: Path, rows: list[dict], sep: str = ",") -> Path:
    lines = [sep.join(HEADER)] + [sep.join({**GOOD, **r}[c] for c in HEADER) for r in rows]
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("AFECCIONES.csv", "ID,AFEC,NUMAFEC\n1,J189,1\n")
        z.writestr("EGRESO.csv", "\n".join(lines).encode("latin-1"))
    return path


def test_renamed_facilities_become_one_hospital():
    links = saeh.link_facilities(FACILITIES)
    assert links["ASIMB000001"] == links["ASSSA000001"]
    assert links["MNIMB000009"] == links["MNSSA000009"]
    assert links["ASSSA000002"] not in (links["ASSSA000001"], links["MNSSA000009"])


def test_cohort_rules_and_outcomes(tmp_path):
    rows = [
        {}, {"MOTEGRE": "5", "EGRESO": "2024-01-04"}, {"MOTEGRE": "4"}, {"MOTEGRE": "9"},
        {"EGRESO": "2024-01-01"},
        {"EDAD": "17"}, {"CVEEDAD": "4"}, {"EDAD": "999"}, {"TIPSERV": "2"}, {"TUHPSIQ": "1"},
        {"DIAG_INI": "O80X"}, {"DIAG_INI": "Z302"}, {"INGRE": "2025-07-01"}, {"CLUES": ""},
        {"DIAG_INI": "Z511"},
    ]
    path = _archive(tmp_path / "a.zip", rows)
    out = saeh.load_discharges([path], saeh.link_facilities(FACILITIES), True, 1)
    assert out.height == 6
    assert sorted(out["death"].to_list(), key=str) == [0.0, 0.0, 0.0, 0.0, 1.0, None]
    assert out["long_stay"].to_list().count(1.0) == 4
    assert out["long_stay"].null_count() == 1


def test_counting_stage_never_returns_outcomes(tmp_path):
    path = _archive(tmp_path / "a.zip", [{}, {"MOTEGRE": "5"}])
    out = saeh.load_discharges([path], {}, False, 1)
    assert not {"death", "long_stay"} & set(out.columns)
    assert out.height == 2


@pytest.mark.parametrize("sep,date", [("|", "02/01/2024"), (";", "2024-01-02 00:00:00")])
def test_other_separators_and_date_styles(tmp_path, sep, date):
    path = _archive(tmp_path / "a.zip", [{"INGRE": date}], sep)
    out = saeh.load_discharges([path], {}, False, 1)
    assert out["admission_date"].to_list() == [dt.date(2024, 1, 2)]


def test_undocumented_layouts_are_refused(tmp_path):
    with zipfile.ZipFile(tmp_path / "b.zip", "w") as z:
        z.writestr("EGRESO.csv", "ID,CLUES\n1,X\n")
    with pytest.raises(ValueError, match="documented columns"):
        saeh.read_record_file(tmp_path / "b.zip", False)
    with pytest.raises(ValueError, match="date formats"):
        saeh.read_record_file(_archive(tmp_path / "c.zip", [{"INGRE": "Jan 2"}]), False)


def test_order_is_by_admission_date_and_does_not_follow_the_file(tmp_path):
    rows = [{"INGRE": f"2024-01-{d:02d}", "EDAD": str(20 + i)}
            for i, d in enumerate([5, 3, 3, 3, 3, 3, 3, 3, 1])]
    out = saeh.load_discharges([_archive(tmp_path / "a.zip", rows)], {}, False, 1)
    assert out["admission_date"].is_sorted()
    ages = out.filter(pl.col("admission_date") == dt.date(2024, 1, 3))["age"].to_list()
    assert ages != sorted(ages)


def test_features_use_training_categories_and_no_forbidden_column(tmp_path):
    out = saeh.load_discharges([_archive(tmp_path / "a.zip", [{}, {"DIAG_INI": "I219"}])], {},
                               True, 1)
    builder = saeh.FeatureBuilder({"J18": "X", "I21": "IX"}).fit(out.head(1))
    names = builder.transform(out).columns
    assert sum(n.startswith("chapter_") for n in names) == 1
    banned = ("death", "stay", "hospital", "clues", "indigen", "entidad", "munic", "derhab",
              "afecprin", "state")
    assert not [n for n in names if any(b in n.lower() for b in banned)]


def test_split_uses_2024_counts_and_keeps_hospitals_apart():
    rows = []
    for h in range(40):
        n = 600 if h < 30 else 20
        rows += [{"hospital_id": f"H{h:02d}", "admission_date": dt.date(2024, 5, 1)}] * n
    split = saeh.split_hospitals(pl.DataFrame(rows), 1)
    assert len(split.certificate) == 21 and len(split.train) == 19
    assert not set(split.certificate) & set(split.train)
    assert all(int(h[1:]) < 30 for h in split.certificate)


def _streams(n: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    out = {}
    for h in range(n):
        lp = rng.normal(rng.normal(-1.5, 0.5), 1.0, 420)
        y = (rng.random(420) < 1 / (1 + np.exp(-lp - rng.normal(0, 0.3)))).astype(float)
        out[f"H{h:03d}"] = (1 / (1 + np.exp(-lp)), y)
    return out


def test_analysis_runs_end_to_end_and_hypotheses_are_hierarchical():
    s = replace(study.Settings(), n_splits=5, boot_batches=2, boot_per_batch=5, boot_splits=2)
    streams, loss = _streams(120, 1), ("brier", "death")
    point = study.cell(streams, loss, 100, s)
    parts = [study.bootstrap_batch(streams, loss, 100, s, b) for b in range(2)]
    assert not np.array_equal(parts[0]["path", "all"], parts[1]["path", "all"])
    draws = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    result = study.hypotheses(point["metrics"], draws, s)
    json.dumps(result)
    # a failed H1 blocks the later hypotheses even when their own criteria are met
    strict = study.hypotheses(point["metrics"], draws, replace(s, min_coverage=1.01))
    assert not any(strict[h]["supported"] for h in ("H1", "H2", "H3"))
    groups = study.coverage_by_group(streams, loss, 100, s)
    assert sum(g["n"] for g in groups["size"]) == 120
    regions = {h: ("north" if i % 3 else "south") for i, h in enumerate(streams)}
    held = study.held_out_regions(streams, regions, loss, 100, s)
    assert held["south"]["n_hospitals"] == 40
    assert 0.5 < study.model_performance(streams)["auroc"] < 1


def test_jobs_can_be_sent_to_worker_processes():
    job = (study.cell, _streams(3, 1), ("decision", "long_stay"), 100, study.Settings())
    assert pickle.loads(pickle.dumps(job))[4] == study.Settings()


def test_stray_quotes_do_not_swallow_code_list_rows(tmp_path):
    path = tmp_path / "list.csv"
    path.write_bytes('CLUES|NOMBRE|CLUES ANTERIOR\nA1|"EL SOL|A0\nB1|LA "LUNA"|B0\nC1|"X"|C0\n'
                     .encode("latin-1"))
    table = saeh.read_code_list(path)
    assert table["CLUES"].to_list() == ["A1", "B1", "C1"]
    links = saeh.link_facilities(table)
    assert all(links[f"{k}1"] == links[f"{k}0"] for k in "ABC")


def test_runner_refuses_to_start_without_registration(monkeypatch):
    spec = importlib.util.spec_from_file_location(
        "run_replay_confirmatory", ROOT / "scripts" / "run_replay_confirmatory.py")
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    monkeypatch.setattr(runner, "load", lambda **_: pytest.fail("data were opened"))
    for bad in ("xxxxx", "zzzzz"):
        monkeypatch.setattr("sys.argv", ["x", "--osf-id", bad, "--stage", "run"])
        with pytest.raises(PermissionError):
            runner.main()
