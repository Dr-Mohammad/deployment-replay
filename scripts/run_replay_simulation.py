#!/usr/bin/env python3
"""Simulation study of the replay certificates (synthetic hospitals only).

Scenarios, fixed before the study was run:

- normal: normal hospital shifts in calibration, independent patients;
- outliers: one hospital in ten has a large shift;
- size: the shift grows with the hospital's number of patients;
- drift: the shift changes over a hospital's patients as a random walk;
- small_network: ``normal`` with 60 hospitals instead of 300;
- new_differs: evaluation hospitals have a larger shift than calibration hospitals, so
  exchangeability fails and coverage is not guaranteed.

Each replicate draws a new network and one split. Writes results/replay/simulation.json.
"""

from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from preflight.replay import BRIER, Look, decision_loss  # noqa: E402
from preflight.replay_eval import build_network, split_metrics, split_roles  # noqa: E402

SEED, ALPHA, REPLICATES, WORKERS = 20261226, 0.10, 400, 8
LOOKS = (Look(50, 0), Look(100, 50), Look(200, 150), Look(400, 350))
HORIZONS = (50, 100, 200, 500)
SCENARIOS = ("normal", "outliers", "size", "drift", "small_network", "new_differs")
LOSSES = {"brier": BRIER, "decision_0.2": decision_loss(0.2)}
OUT = ROOT / "results" / "replay" / "simulation.json"


def draw_hospital(rng, scenario: str, needed: int, is_new: bool):
    size = needed + int(rng.exponential(600))
    shift = rng.normal(0, 0.3)
    if scenario == "outliers" and rng.random() < 0.1:
        shift += rng.choice([-1, 1]) * 1.5
    if scenario == "size":
        shift += 0.5 * np.log(size / needed)
    if scenario == "new_differs" and is_new:
        shift += 0.4
    lp = rng.normal(rng.normal(-1.4, 0.5), rng.uniform(0.8, 1.2), size)
    path = np.cumsum(rng.normal(0, 0.02, size)) if scenario == "drift" else 0.0
    y = rng.random(size) < 1 / (1 + np.exp(-lp - shift - path))
    return 1 / (1 + np.exp(-lp)), y.astype(float)


def replicate(job):
    scenario, loss, horizon, rep = job
    n = 60 if scenario == "small_network" else 300
    key = [SEED, SCENARIOS.index(scenario), horizon, rep]
    roles, rng = split_roles(n, SEED, rep), np.random.default_rng(key)
    new = set(roles[2].tolist())
    needed = LOOKS[-1].seen + horizon
    hospitals = [draw_hospital(rng, scenario, needed, i in new) for i in range(n)]
    metrics = split_metrics(build_network(hospitals, LOSSES[loss], LOOKS, horizon), roles, ALPHA)
    return (scenario, loss, horizon), metrics


def main() -> int:
    t0 = time.time()
    jobs = [(s, loss, m, r) for s in SCENARIOS for loss in LOSSES for m in HORIZONS
            for r in range(REPLICATES) if loss == "brier" or m == 100]
    cells: dict[tuple, list] = {}
    with ProcessPoolExecutor(WORKERS) as pool:
        for cell, metrics in pool.map(replicate, jobs, chunksize=20):
            cells.setdefault(cell, []).append(metrics)
    rows = []
    for (scenario, loss, horizon), runs in cells.items():
        for method, look in runs[0]:
            values = np.array([r[method, look] for r in runs])
            finite = np.isfinite(values[:, 1])
            rows.append({
                "scenario": scenario, "loss": loss, "horizon": horizon, "method": method,
                "look": look, "coverage": float(values[:, 0].mean()),
                "coverage_se": float(values[:, 0].std(ddof=1) / len(runs) ** 0.5),
                "mean_bound": float(values[finite, 1].mean()) if finite.any() else None,
                "share_infinite": float(1 - finite.mean())})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "status": "SIMULATION", "alpha": ALPHA, "replicates": REPLICATES, "seed": SEED,
        "looks": [[k.seen, k.labels] for k in LOOKS], "rows": rows}, indent=1) + "\n",
        encoding="utf-8")
    print(f"Wrote {OUT} in {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
