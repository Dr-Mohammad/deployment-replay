#!/usr/bin/env python3
"""POST HOC analyses of the replay study (not registered; they confirm nothing).

Planned after the registered results were known, to examine the weak points they showed.
Everything below was fixed, and the script committed, before any of it was computed. All
results are reported whatever they show. The registered models are retrained with the same
code and seed, and the run stops unless they reproduce the registered performance and
primary-cell results; the registered output is not rewritten.

A. Random effects inside replay. The random-effects forecast and spread, fitted on set B,
   are calibrated by replay on set C. Mexican data: 36 combinations, three looks. Brazilian
   2021 data: 18 combinations. Simulation: six scenarios, Brier score, horizon 100, the
   networks of the simulation study. Compared with plain replay and plain random effects.
B. Calibration by hospital volume. Three equal groups by cohort admissions in 2023, known
   before the first look. Primary combination, three looks; coverage by thirds of 2023
   volume and of the stream size used in the registered analysis.
C. Real reporting delay. At admission number 50, 100 or 200 a hospital knows the outcomes of
   patients discharged before that day. LightGBM, Brier score, horizon 100, both outcomes;
   replay, plain and wrapped random effects.
D. Women and men. Performance of the primary model by recorded sex, and the replay
   certificate when each hospital's sequence holds patients of one sex only. LightGBM,
   death, Brier score, horizon 100, three looks.

200 re-splits, alpha 0.10, seed 20261226. Intervals for B, C and the primary combination of
A: hospital bootstrap, 400 replicates of 20 re-splits.

Writes results/replay/posthoc.json (aggregates only).
"""

from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import run_replay_confirmatory as registered  # noqa: E402
import run_replay_development as development  # noqa: E402
import run_replay_simulation as simulation  # noqa: E402

from preflight import replay_posthoc as post  # noqa: E402
from preflight import replay_study as study  # noqa: E402
from preflight import saeh  # noqa: E402
from preflight.replay import BRIER, forecast_look, replay_table, single_look_bound  # noqa: E402  # noqa: E402
from preflight.replay_eval import eligible, random_effects_bound, split_roles  # noqa: E402

SETTINGS = study.Settings()
SEED, ALPHA, N_SPLITS = SETTINGS.seed, SETTINGS.alpha, SETTINGS.n_splits
WORKERS, BATCHES, BOOT_PER_BATCH, BOOT_SPLITS = 12, 8, 50, 20
LOOKS = {f"{k.seen}/{k.labels}": k for k in SETTINGS.looks}
OUT = ROOT / "results" / "replay" / "posthoc.json"


def three_bounds(table):
    """Plain replay, plain random effects and random effects inside replay."""
    def bounds(fit, cal):
        learn = np.concatenate([fit, cal])
        return {"replay": single_look_bound(forecast_look(table, fit), table.target, cal, ALPHA),
                "random_effects": random_effects_bound(table, learn, ALPHA),
                "wrapped": post.wrapped_random_effects(table, fit, cal, ALPHA)}
    return bounds


def as_dict(result: dict) -> dict:
    return {m: {g: {"coverage": v[0], "mean_bound": v[1]} for g, v in by.items()}
            for m, by in result.items()}


def thirds(values: np.ndarray) -> np.ndarray:
    return np.searchsorted(np.quantile(values, [1 / 3, 2 / 3]), values, side="left") + 1


def wrapped_cell(job) -> dict:
    head, hospitals, loss, horizon = job
    kept = [h for h in hospitals if eligible(*h, SETTINGS.looks, horizon)]
    out = {}
    for name, look in LOOKS.items():
        table = replay_table(kept, resolve(loss), look, horizon)
        out[name] = as_dict(post.coverage(table.target, three_bounds(table), SEED, N_SPLITS))
    return {**head, "n_hospitals": len(kept), "looks": out}


def resolve(loss: tuple[str, str]):
    """(source, name): losses are rebuilt in the worker because functions do not pickle."""
    source, name = loss
    return development.LOSSES[name] if source == "brazil" else SETTINGS.loss(name, source)


def simulated(job) -> tuple[str, dict]:
    """One network of the simulation study, drawn with its own seeds."""
    scenario, rep = job
    n = 60 if scenario == "small_network" else 300
    horizon, looks = 100, simulation.LOOKS
    key = [simulation.SEED, simulation.SCENARIOS.index(scenario), horizon, rep]
    roles, rng = split_roles(n, simulation.SEED, rep), np.random.default_rng(key)
    new = set(roles[2].tolist())
    hospitals = [simulation.draw_hospital(rng, scenario, looks[-1].seen + horizon, i in new)
                 for i in range(n)]
    out = {}
    for look in looks:
        table = replay_table(hospitals, BRIER, look, horizon)
        for m, u in three_bounds(table)(*roles[:2]).items():
            out[m, f"{look.seen}/{look.labels}"] = (
                float((table.target <= u)[roles[2]].mean()), float(u[roles[2]].mean()))
    return scenario, out


def table_for(name: str, data: dict, look: str):
    if name == "delay":
        return post.delayed_table(data["hospitals"], BRIER, int(look), 100)
    return replay_table(data["hospitals"], BRIER, LOOKS[look], 100)


def bounds_for(name: str, data: dict, table):
    if name != "volume":
        return three_bounds(table)
    groups = data["groups"]["volume"]
    return lambda fit, cal: {
        "replay": single_look_bound(forecast_look(table, fit), table.target, cal, ALPHA),
        "by_volume": post.group_bound(table, fit, cal, groups, ALPHA)}


def point(job) -> dict:
    name, data, look = job
    table = table_for(name, data, look)
    return {**as_dict(post.coverage(table.target, bounds_for(name, data, table), SEED, N_SPLITS,
                                    data.get("groups"))),
            "mean_target": float(table.target.mean()),
            "known_outcomes": [float(v) for v in np.quantile(table.n_labels, [0.25, 0.5, 0.75])]}


def boot(job) -> list[dict]:
    (name, data, look), batch = job
    table = table_for(name, data, look)
    return post.bootstrap_coverage(table.target, bounds_for(name, data, table), SEED, BOOT_SPLITS,
                                   BOOT_PER_BATCH, data.get("groups"), stream=batch)


def intervals(draws: list[dict]) -> dict:
    """Percentile intervals of coverage, and of its difference from plain replay."""
    out: dict = {}
    for m in draws[0]:
        for g in draws[0][m]:
            values = np.array([d[m][g] for d in draws])
            base = np.array([d["replay"][g] for d in draws])
            out.setdefault(m, {})[g] = {
                "coverage": np.quantile(values[:, 0], [0.025, 0.975]).tolist(),
                "coverage_minus_replay": np.quantile(
                    values[:, 0] - base[:, 0], [0.025, 0.975]).tolist(),
                "bound_relative_to_replay": np.quantile(
                    values[:, 1] / base[:, 1] - 1, [0.025, 0.975]).tolist()}
    return out


def discharge_dates(links: dict[str, str]) -> pl.DataFrame:
    """Discharge date of every cohort row, rebuilt with the loader's filter and order."""
    raw = pl.concat([saeh.read_record_file(registered.RAW / f, True) for f in registered.FILES])
    order = np.random.default_rng([SEED, 1]).permutation(raw.height)
    clues = pl.col("CLUES").str.to_uppercase()
    icd3 = pl.col("DIAG_INI").fill_null("").str.to_uppercase().str.replace_all(
        r"[^A-Z0-9]", "").str.slice(0, 3)
    return raw.with_columns(
        pl.Series("tie", order),
        clues.replace_strict(links, default=clues, return_dtype=pl.String).alias("hospital_id"),
        pl.col("EDAD").cast(pl.Float64, strict=False).alias("age"), icd3.alias("icd3"),
    ).filter(
        (pl.col("CLUES").fill_null("") != "")
        & pl.col("INGRE").is_between(saeh.TRAIN_WINDOW[0], saeh.STREAM_WINDOW[1])
        & (pl.col("TIPSERV") == "1") & (pl.col("CVEEDAD") == "5")
        & pl.col("age").is_between(18, 120)
        & ~pl.col("TUHPSIQ").fill_null("").is_in(["1", "2", "3"])
        & ~pl.col("icd3").str.starts_with("O") & ~pl.col("icd3").str.contains(r"^Z3")
    ).sort("hospital_id", "INGRE", "tie").select(
        "hospital_id", pl.col("INGRE").alias("admission_date"), "age",
        pl.col("EGRESO").alias("discharge_date"))


def check_reproduced(streams: dict) -> dict:
    """The retrained models must give the registered performance and primary cell."""
    done = json.loads((registered.OUT / "saeh_confirmatory.json").read_text("utf-8"))
    worst = 0.0
    for key, stored in done["models"].items():
        again = study.model_performance(streams[tuple(key.split("|"))])
        worst = max(worst, *(abs(again[k] - stored[k]) for k in stored))
    task, kind, loss, horizon = SETTINGS.primary
    cell = study.cell(streams[task, kind], (loss, task), horizon, SETTINGS)
    stored = next(c for c in done["cells"] if (c["task"], c["model"], c["loss"], c["horizon"])
                  == SETTINGS.primary)
    for key, value in stored["metrics"].items():
        worst = max(worst, *(abs(cell["metrics"][key][k] - value[k]) for k in value))
    if worst > 1e-9:
        raise RuntimeError(f"the registered results were not reproduced (difference {worst})")
    return {"largest_difference_from_registered_output": worst}


def main() -> int:
    t0 = time.time()
    cohort, split, _, links = registered.load(outcomes=True)
    dates = discharge_dates(links)
    if not dates.select("hospital_id", "admission_date", "age").equals(
            cohort.select("hospital_id", "admission_date", "age")):
        raise RuntimeError("discharge dates do not line up with the cohort")
    cohort = cohort.with_columns(dates["discharge_date"])
    streams = registered.predict(cohort, split)
    report = {"status": "POST_HOC (not registered; planned after the registered results)",
              "seed": SEED, "alpha": ALPHA, "n_resplits": N_SPLITS,
              "n_bootstrap": BATCHES * BOOT_PER_BATCH, "check": check_reproduced(streams)}
    print("registered results reproduced", report["check"], f"{time.time() - t0:.0f} s", flush=True)

    rows = {str(g["hospital_id"][0]): g for g in registered.stream_rows(cohort, split)
            .partition_by("hospital_id", maintain_order=True)}
    day = pl.Date
    main_streams = streams["death", "lightgbm"]
    ids = study.eligible_ids(main_streams, 100, SETTINGS)
    before = dict(cohort.filter(pl.col("admission_date").is_between(*saeh.TRAIN_WINDOW))
                  .group_by("hospital_id").len().iter_rows())
    volume = np.array([before.get(h, 0) for h in ids])
    size = np.array([main_streams[h][0].size for h in ids])

    jobs = {("volume", look): ("volume", {
        "hospitals": [main_streams[h] for h in ids],
        "groups": {"volume": thirds(volume), "stream": thirds(size)}}, look) for look in LOOKS}
    jobs |= {("wrapped", look): ("wrapped", {"hospitals": [main_streams[h] for h in ids]}, look)
             for look in LOOKS}
    for task in study.TASKS:
        s = streams[task, "lightgbm"]
        delayed = [(*s[h], rows[h]["admission_date"].cast(day).to_physical().to_numpy(),
                    rows[h]["discharge_date"].cast(day).to_physical().cast(pl.Float64)
                    .fill_null(float("inf")).to_numpy())
                   for h in study.eligible_ids(s, 100, SETTINGS)]
        jobs |= {(f"delay_{task}", str(k.seen)): ("delay", {"hospitals": delayed}, str(k.seen))
                 for k in SETTINGS.looks}
    sexes = {}
    for sex, code in (("women", 0.0), ("men", 1.0)):
        one = {}
        for h, (p, y) in main_streams.items():
            keep = (rows[h]["male"] == code).fill_null(False).to_numpy()
            one[h] = (p[keep], y[keep])
        kept = study.eligible_ids(one, 100, SETTINGS)
        sexes[sex] = {"model": study.model_performance(one), "n_hospitals": len(kept)}
        jobs |= {(f"sex_{sex}", look): ("sex", {"hospitals": [one[h] for h in kept]}, look)
                 for look in LOOKS}
    grid = [({"task": t, "model": m, "loss": name, "horizon": h}, list(s.values()), (t, name), h)
            for (t, m), s in streams.items() for name in study.LOSSES for h in SETTINGS.horizons]
    grid += [({"task": "brazil_2021", "model": m, "loss": name, "horizon": h},
              hospitals, ("brazil", name), h)
             for m in development.MODELS for hospitals in [development.load(m)]
             for name in development.LOSSES for h in development.HORIZONS]
    networks = [(s, r) for s in simulation.SCENARIOS for r in range(simulation.REPLICATES)]

    with ProcessPoolExecutor(WORKERS) as pool:
        points = {k: pool.submit(point, j) for k, j in jobs.items()}
        boots = {k: [pool.submit(boot, (j, b)) for b in range(BATCHES)]
                 for k, j in jobs.items() if not k[0].startswith("sex")}
        cells = pool.map(wrapped_cell, grid)
        sims: dict[str, list] = {}
        for scenario, result in pool.map(simulated, networks, chunksize=20):
            sims.setdefault(scenario, []).append(result)
        report["wrapped_cells"] = list(cells)
        report["simulation"] = [
            {"scenario": s, "method": m, "look": k,
             "coverage": float(np.mean([r[m, k][0] for r in runs])),
             "mean_bound": float(np.mean([r[m, k][1] for r in runs]))}
            for s, runs in sims.items() for m, k in runs[0]]
        report["analyses"] = {}
        for (name, look), f in points.items():
            entry = f.result()
            if (name, look) in boots:
                entry["ci"] = intervals([d for b in boots[name, look] for d in b.result()])
            report["analyses"].setdefault(name, {})[look] = entry
    report["volume_thirds"] = np.quantile(volume, [1 / 3, 2 / 3]).tolist()
    report["sex"] = sexes
    report["runtime_seconds"] = round(time.time() - t0)
    OUT.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    print(f"Wrote {OUT} in {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
