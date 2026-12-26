#!/usr/bin/env python3
"""POST HOC development run of the replay certificates on SIVEP-Gripe 2021 (not registered).

The outcomes were read under OSF uj8gn before the method was designed, so these numbers
develop the method and confirm nothing. Fixed here before any of them was computed, and all
reported whatever they show: looks (admissions seen/outcomes known) 50/0, 100/50 and
200/150; horizons 50, 100 and 200; Brier, log and decision loss at 0.2; LightGBM and
logistic regression; alpha 0.10; 200 re-splits. Primary cell: Brier, horizon 100, with a
hospital bootstrap (100 replicates of 20 re-splits).

Reads results/tmp/replay/ (scripts/cache_replay_sivep.py). Writes the aggregate
results/replay/development_sivep2021.json.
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
from preflight.replay import BRIER, LOG, Look, decision_loss  # noqa: E402
from preflight.replay_eval import bootstrap, build_network, eligible, evaluate  # noqa: E402

SEED, ALPHA, N_SPLITS, N_BOOT, BOOT_SPLITS, WORKERS = 20261226, 0.10, 200, 100, 20, 6
LOOKS = (Look(50, 0), Look(100, 50), Look(200, 150))
HORIZONS = (50, 100, 200)
LOSSES = {"brier": BRIER, "log": LOG, "decision_0.2": decision_loss(0.2)}
MODELS = ("lightgbm", "logistic_regression")
CACHE = ROOT / "results" / "tmp" / "replay"
OUT = ROOT / "results" / "replay" / "development_sivep2021.json"


def load(model: str) -> list[tuple[np.ndarray, np.ndarray]]:
    frame = pl.read_parquet(CACHE / f"sivep2021_{model}.parquet")
    return [(g["p"].to_numpy(), g["y"].fill_null(float("nan")).to_numpy())
            for g in frame.partition_by("hospital_id", maintain_order=True)]


def cell(job: tuple[str, str, int, bool]) -> dict:
    model, loss, horizon, boot = job
    hospitals = load(model)
    kept = [h for h in hospitals if eligible(*h, LOOKS, horizon)]
    net = build_network(kept, LOSSES[loss], LOOKS, horizon)
    head = {"model": model, "loss": loss, "horizon": horizon, "n_hospitals": len(kept),
            "n_hospitals_available": len(hospitals)}
    if not boot:
        return {**head, "metrics": evaluate(net, ALPHA, N_SPLITS, SEED)}
    draws = bootstrap(net, ALPHA, N_BOOT, BOOT_SPLITS, SEED)
    out = {}
    for (method, look), values in draws.items():
        lo, hi = np.quantile(values, [0.025, 0.975], axis=0)
        out[f"{method}|{look}"] = {"coverage_ci": [float(lo[0]), float(hi[0])],
                                   "mean_bound_ci": [float(lo[1]), float(hi[1])]}
    pairs = [(("replay", k), (other, k)) for k in ("50/0", "100/50", "200/150")
             for other in ("replay_constant", "whole_constant", "whole_case_mix",
                           "random_effects", "local")]
    pairs += [(("replay", k), ("replay", "50/0")) for k in ("100/50", "200/150")]
    pairs += [(("path", "all"), ("bonferroni", "all"))]
    ratios = {}
    for a, b in pairs:
        if b in draws:
            r = draws[a][:, 1] / draws[b][:, 1] - 1
            ratios[f"{'|'.join(a)} vs {'|'.join(b)}"] = [float(v)
                                                         for v in np.quantile(r, [0.025, 0.975])]
    return {**head, "intervals": out, "relative_bound_ci": ratios}


def main() -> int:
    t0 = time.time()
    jobs = [(m, "brier", 100, True) for m in MODELS]
    jobs += [(m, loss, h, False) for m in MODELS for loss in LOSSES for h in HORIZONS]
    with ProcessPoolExecutor(WORKERS) as pool:
        cells = list(pool.map(cell, jobs))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "status": "POST_HOC_DEVELOPMENT (not registered; outcomes read under OSF uj8gn)",
        "alpha": ALPHA, "n_resplits": N_SPLITS, "n_bootstrap": N_BOOT, "seed": SEED,
        "looks": [[k.seen, k.labels] for k in LOOKS],
        "cells": [c for c in cells if "metrics" in c],
        "bootstrap": [c for c in cells if "intervals" in c]}, indent=1) + "\n",
        encoding="utf-8")
    print(f"Wrote {OUT} in {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
