"""Registered analysis of the replay study on SAEH discharges (paper/jbi_v2/registration.md).

``Settings`` holds every registered number. The functions take hospitals as arrays, so the
tests run the whole analysis on synthetic data.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
from sklearn.metrics import roc_auc_score

from preflight.replay import BRIER, LOG, Look, Loss, decision_loss
from preflight.replay_eval import (
    Network,
    bootstrap,
    bounds_for_split,
    build_network,
    eligible,
    evaluate,
    split_roles,
)

Hospital = tuple[np.ndarray, np.ndarray]
LossKey = tuple[str, str]  # (loss, task); names, because worker processes cannot receive functions


@dataclass(frozen=True)
class Settings:
    seed: int = 20261226
    alpha: float = 0.10
    looks: tuple[Look, ...] = (Look(50, 0), Look(100, 50), Look(200, 150))
    horizons: tuple[int, ...] = (50, 100, 200)
    n_splits: int = 200
    boot_batches: int = 10
    boot_per_batch: int = 100
    boot_splits: int = 20
    min_hospitals: int = 100
    min_coverage: float = 0.88
    primary: tuple[str, str, str, int] = ("death", "lightgbm", "brier", 100)
    decision_threshold: Mapping[str, float] = field(
        default_factory=lambda: {"death": 0.1, "long_stay": 0.3})

    def loss(self, name: str, task: str) -> Loss:
        return {"brier": BRIER, "log": LOG,
                "decision": decision_loss(self.decision_threshold[task])}[name]


TASKS = ("death", "long_stay")
MODELS = ("lightgbm", "logistic_regression")
LOSSES = ("brier", "log", "decision")


def eligible_ids(streams: Mapping[str, Hospital], horizon: int, settings: Settings) -> list[str]:
    return sorted(h for h, (p, y) in streams.items() if eligible(p, y, settings.looks, horizon))


def network(streams: Mapping[str, Hospital], loss: LossKey, horizon: int,
            settings: Settings) -> tuple[list[str], Network]:
    ids = eligible_ids(streams, horizon, settings)
    return ids, build_network([streams[h] for h in ids], settings.loss(*loss),
                              settings.looks, horizon)


def cell(streams: Mapping[str, Hospital], loss: LossKey, horizon: int, settings: Settings) -> dict:
    """Coverage and mean bound of every method at every look."""
    ids, net = network(streams, loss, horizon, settings)
    return {"n_hospitals": len(ids), "mean_target": {
        f"{k.seen}/{k.labels}": float(t.target.mean()) for k, t in net.tables.items()},
        "metrics": evaluate(net, settings.alpha, settings.n_splits, settings.seed)}


def bootstrap_batch(streams: Mapping[str, Hospital], loss: LossKey, horizon: int,
                    settings: Settings, batch: int) -> dict[tuple[str, str], np.ndarray]:
    _, net = network(streams, loss, horizon, settings)
    return bootstrap(net, settings.alpha, settings.boot_per_batch, settings.boot_splits,
                     settings.seed, stream=batch)


def _interval(values: np.ndarray) -> list[float]:
    return [float(v) for v in np.quantile(values, [0.025, 0.975])]


def hypotheses(point: dict[str, dict], draws: dict[tuple[str, str], np.ndarray],
               settings: Settings) -> dict:
    """H1, H2 and H3 in order; a later one is confirmatory only if the earlier ones hold."""
    first, last = (f"{k.seen}/{k.labels}" for k in (settings.looks[0], settings.looks[-1]))

    def coverage_gain(a: str, b: str, look: str) -> dict:
        diff = draws[a, look][:, 0] - draws[b, look][:, 0]
        return {"estimate": point[f"{a}|{look}"]["coverage"] - point[f"{b}|{look}"]["coverage"],
                "ci": _interval(diff)}

    looks = [f"{k.seen}/{k.labels}" for k in settings.looks]
    single = {k: {"coverage": point[f"replay|{k}"]["coverage"],
                  "ci": _interval(draws["replay", k][:, 0])} for k in looks}
    whole = coverage_gain("replay", "whole_constant", first)
    path, bonf = point["path|all"], point["bonferroni|all"]
    ratio = draws["path", "all"][:, 1] / draws["bonferroni", "all"][:, 1] - 1
    tighter = {"estimate": path["mean_bound"] / bonf["mean_bound"] - 1, "ci": _interval(ratio)}
    updated = coverage_gain("replay", "random_effects", last)
    local = coverage_gain("replay", "local", last)
    met = [
        min(v["coverage"] for v in single.values()) >= settings.min_coverage
        and whole["ci"][0] > 0,
        path["coverage"] >= settings.min_coverage and tighter["ci"][1] < 0,
        updated["ci"][0] > 0 and local["ci"][0] > 0,
    ]
    return {
        "H1": {"coverage_by_look": single, "minus_whole_constant": whole, "supported": met[0]},
        "H2": {"coverage": path["coverage"], "ci": _interval(draws["path", "all"][:, 0]),
               "relative_to_bonferroni": tighter, "criteria_met": met[1],
               "supported": all(met[:2])},
        "H3": {"minus_random_effects": updated, "minus_local": local, "criteria_met": met[2],
               "supported": all(met)},
    }


def coverage_by_group(streams: Mapping[str, Hospital], loss: LossKey, horizon: int,
                      settings: Settings) -> dict:
    """Day-0 coverage of the replay bound by thirds of hospital size and mean risk."""
    _, net = network(streams, loss, horizon, settings)
    look = settings.looks[0]
    table = net.tables[look]
    size = np.array([streams[h][0].size for h in eligible_ids(streams, horizon, settings)])
    hits, seen = np.zeros(net.size), np.zeros(net.size)
    for i in range(settings.n_splits):
        fit, cal, new = split_roles(net.size, settings.seed, i)
        bound = bounds_for_split(net, fit, cal, settings.alpha)["replay"][look]
        hits[new] += (table.target <= bound)[new]
        seen[new] += 1
    out = {}
    for name, values in (("size", size), ("mean_risk", table.mean_p)):
        third = np.searchsorted(np.quantile(values, [1 / 3, 2 / 3]), values, side="left")
        out[name] = [{"n": int((third == j).sum()),
                      "coverage": float(hits[third == j].sum() / seen[third == j].sum())}
                     for j in range(3)]
    return out


def held_out_regions(streams: Mapping[str, Hospital], regions: Mapping[str, str], loss: LossKey,
                     horizon: int, settings: Settings) -> dict:
    """Forecaster and calibration from the other regions, evaluation in the held-out one."""
    ids, net = network(streams, loss, horizon, settings)
    where = np.array([regions.get(h, "unknown") for h in ids])
    look, out = settings.looks[0], {}
    for region in sorted(set(where) - {"unknown"}):
        new, others = np.flatnonzero(where == region), np.flatnonzero(where != region)
        if others.size < 60:
            continue
        cover = {"replay": [], "whole_constant": [], "random_effects": []}
        for i in range(settings.n_splits):
            order = np.random.default_rng([settings.seed, 3, i]).permutation(others)
            cut = int(round(order.size * 0.35 / 0.75))
            bounds = bounds_for_split(net, order[:cut], order[cut:], settings.alpha)
            for name, values in cover.items():
                values.append((net.tables[look].target <= bounds[name][look])[new].mean())
        out[region] = {"n_hospitals": int(new.size),
                       **{name: float(np.mean(v)) for name, v in cover.items()}}
    return out


def model_performance(streams: Mapping[str, Hospital]) -> dict:
    p = np.concatenate([s[0] for s in streams.values()])
    y = np.concatenate([s[1] for s in streams.values()])
    known = ~np.isnan(y)
    p, y = p[known], y[known]
    return {"n": int(y.size), "event_rate": float(y.mean()), "mean_risk": float(p.mean()),
            "auroc": float(roc_auc_score(y, p)), "brier": float(((y - p) ** 2).mean())}
