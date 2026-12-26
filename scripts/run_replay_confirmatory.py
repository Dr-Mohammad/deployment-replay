#!/usr/bin/env python3
"""Confirmatory replay study on Mexican hospital discharges (paper/jbi_v2/registration.md).

Both stages refuse to start unless git tag ``replay-prereg`` holds a registration naming
``osf.io/<id>`` and the frozen commit, and the code equals that commit.

--stage count   hospitals and admissions only; the outcome columns are not read. Stops the
                study if fewer than 100 certificate hospitals have enough admissions.
--stage run     trains the models and runs the registered analysis once.

Writes results/replay/saeh_counts.json and results/replay/saeh_confirmatory.json (hospital
and group summaries only) and refuses to overwrite the second.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from preflight import replay_study as study  # noqa: E402
from preflight import saeh  # noqa: E402
from preflight.models import train_view_model  # noqa: E402
from preflight.study2 import assert_registered  # noqa: E402

TAG, REGISTRATION = "replay-prereg-a1", Path("paper/jbi_v2/registration.md")
RAW, LISTS = ROOT / "data/raw/saeh", ROOT / "data/raw/saeh_docs/catalogos"
FILES = tuple(f"ssa_egresos_{year}.zip" for year in (2023, 2024, 2025))
OUT = ROOT / "results" / "replay"
WORKERS = 8
SETTINGS = study.Settings()


def load(outcomes: bool) -> tuple[pl.DataFrame, saeh.HospitalSplit, pl.DataFrame, dict]:
    facilities = saeh.read_code_list(LISTS / "CATCLUES.csv")
    links = saeh.link_facilities(facilities)
    cohort = saeh.load_discharges([RAW / f for f in FILES], links, outcomes, SETTINGS.seed)
    return cohort, saeh.split_hospitals(cohort, SETTINGS.seed), facilities, links


def stream_rows(cohort: pl.DataFrame, hospitals: saeh.HospitalSplit) -> pl.DataFrame:
    return cohort.filter(pl.col("hospital_id").is_in(list(hospitals.certificate))
                         & pl.col("admission_date").is_between(*saeh.STREAM_WINDOW))


def count(meta: dict) -> int:
    cohort, hospitals, facilities, links = load(outcomes=False)
    rows = stream_rows(cohort, hospitals)
    sizes = rows.group_by("hospital_id").len()["len"].to_numpy()
    last = max(k.seen for k in SETTINGS.looks)
    enough = {str(m): int((sizes >= last + m).sum()) for m in SETTINGS.horizons}
    regions = saeh.hospital_regions(facilities, links)
    primary = enough[str(SETTINGS.primary[3])]
    report = {
        **meta, "stage": "count (no outcome column read)",
        "sha256": {f: hashlib.sha256((RAW / f).read_bytes()).hexdigest() for f in FILES},
        "n_admissions_cohort": cohort.height,
        "n_hospitals_train": len(hospitals.train),
        "n_hospitals_certificate": len(hospitals.certificate),
        "n_facility_codes": cohort["clues"].n_unique(),
        "n_admissions_streams": rows.height,
        "stream_size_quartiles": [float(q) for q in np.quantile(sizes, [0.25, 0.5, 0.75])],
        "hospitals_with_enough_admissions": enough,
        "certificate_hospitals_by_region": dict(pl.Series(
            [regions.get(h, "unknown") for h in hospitals.certificate]).value_counts().rows()),
        "feasible": primary >= SETTINGS.min_hospitals,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "saeh_counts.json").write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=1))
    return 0


def predict(cohort: pl.DataFrame, hospitals: saeh.HospitalSplit) -> dict:
    """(task, model) -> hospital -> predicted risks and outcomes in admission order."""
    train = cohort.filter(pl.col("hospital_id").is_in(list(hospitals.train))
                          & pl.col("admission_date").is_between(*saeh.TRAIN_WINDOW))
    rows = stream_rows(cohort, hospitals)
    chapters = saeh.chapter_map(saeh.read_code_list(LISTS / "CAT_CIE_10_2021.csv"))
    builder = saeh.FeatureBuilder(chapters).fit(train)
    x_train, x_new = builder.transform(train), builder.transform(rows)
    streams = {}
    for task in study.TASKS:
        labels = train.select("record_id", pl.col(task).alias("y_t1"))
        for kind in study.MODELS:
            model = train_view_model(x_train, labels, view="F", seed=SETTINGS.seed,
                                     model_kind=kind)
            table = rows.select("hospital_id", pl.col(task).fill_null(float("nan")).alias("y"),
                                pl.Series("p", model.predict_proba(x_new)))
            streams[task, kind] = {
                str(g["hospital_id"][0]): (g["p"].to_numpy(), g["y"].to_numpy())
                for g in table.partition_by("hospital_id", maintain_order=True)}
            print(f"trained {kind} for {task}", flush=True)
    return streams


def run(meta: dict) -> int:
    path = OUT / "saeh_confirmatory.json"
    if path.exists():
        raise FileExistsError(f"{path} exists; the registered analysis runs once")
    counts = json.loads((OUT / "saeh_counts.json").read_text("utf-8"))
    if not counts["feasible"]:
        raise RuntimeError("too few certificate hospitals: the registration stops the study")
    t0 = time.time()
    cohort, hospitals, facilities, links = load(outcomes=True)
    streams = predict(cohort, hospitals)
    regions = saeh.hospital_regions(facilities, links)
    task, kind, loss_name, horizon = SETTINGS.primary
    main_streams = streams[task, kind]
    cells = {}
    with ProcessPoolExecutor(WORKERS) as pool:
        batches = [pool.submit(study.bootstrap_batch, main_streams, (loss_name, task),
                               horizon, SETTINGS, b) for b in range(SETTINGS.boot_batches)]
        for (t, m), s in streams.items():
            for name in study.LOSSES:
                for h in SETTINGS.horizons:
                    cells[t, m, name, h] = pool.submit(study.cell, s, (name, t), h, SETTINGS)
        done = {key: f.result() for key, f in cells.items()}
        parts = [f.result() for f in batches]
    draws = {key: np.concatenate([p[key] for p in parts]) for key in parts[0]}
    loss = (loss_name, task)
    report = {
        **meta, "stage": "confirmatory", "seed": SETTINGS.seed, "alpha": SETTINGS.alpha,
        "primary_cell": list(SETTINGS.primary),
        "n_bootstrap": SETTINGS.boot_batches * SETTINGS.boot_per_batch,
        "hypotheses": study.hypotheses(done[SETTINGS.primary]["metrics"], draws, SETTINGS),
        "primary_intervals": {"|".join(k): {
            "coverage": np.quantile(v[:, 0], [0.025, 0.975]).tolist(),
            "mean_bound": np.quantile(v[:, 1], [0.025, 0.975]).tolist()}
            for k, v in draws.items()},
        "cells": [dict(zip(("task", "model", "loss", "horizon"), k, strict=True), **v)
                  for k, v in done.items()],
        "by_group": study.coverage_by_group(main_streams, loss, horizon, SETTINGS),
        "held_out_regions": study.held_out_regions(main_streams, regions, loss, horizon,
                                                   SETTINGS),
        "models": {"|".join(k): study.model_performance(s) for k, s in streams.items()},
        "runtime_seconds": round(time.time() - t0),
    }
    path.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(report["hypotheses"], indent=1))
    print(f"Wrote {path}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--osf-id", required=True)
    parser.add_argument("--stage", choices=("count", "run"), required=True)
    args = parser.parse_args()
    sha = assert_registered(args.osf_id, ROOT, tag=TAG, registration=REGISTRATION)
    meta = {"osf": f"osf.io/{args.osf_id}", "code_freeze": sha}
    return count(meta) if args.stage == "count" else run(meta)


if __name__ == "__main__":
    raise SystemExit(main())
