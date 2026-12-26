"""Exploratory key-subgroup certificate intervals for the Study 1 confirmatory export.

Uses only the suppressed hospital-level aggregate export. Subgroups are fixed
tertiles of label-free hospital features (hospital size, mean case-mix age and
clinical documentation completeness). For each subgroup, coverage and mean
slack are recomputed across the 200 preregistered B/C/D re-splits and
hospital-bootstrap resamples, with copies of a hospital keeping its subgroup
membership.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from preflight.baselines import build_forecasters
from preflight.config import load_config
from preflight.conformal import SplitConformalUpper
from preflight.splits import resplit_confirmatory

SUBGROUP_DIMENSIONS: dict[str, str] = {
    "hospital_size": "patient_count",
    "case_mix_age": "case_mix_age",
    "documentation_completeness": "doc_completeness_clinical",
}
SUBGROUP_LEVELS: tuple[str, ...] = ("low", "middle", "high")
SUBGROUP_METHODS: tuple[str, ...] = (
    "case_mix",
    "cpd_ridge",
    "self_confidence",
    "label_free_ridge",
)


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _summarise(values: list[float]) -> dict[str, Any]:
    array = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=float)
    if array.size == 0:
        return {"n": 0, "mean": None, "sd": None, "ci_low": None, "ci_high": None}
    return {
        "n": int(array.size),
        "mean": _jsonable(float(array.mean())),
        "sd": _jsonable(float(array.std(ddof=1))) if array.size > 1 else None,
        "ci_low": _jsonable(float(np.percentile(array, 2.5))),
        "ci_high": _jsonable(float(np.percentile(array, 97.5))),
    }


def tertile_labels(values: np.ndarray) -> tuple[np.ndarray, list[float]]:
    """Assign 0/1/2 tertile labels and return the two cut points."""
    array = np.asarray(values, dtype=float)
    cuts = [float(v) for v in np.percentile(array, [100.0 / 3.0, 200.0 / 3.0])]
    labels = np.digitize(array, cuts)
    return labels.astype(int), cuts


def _subset_by_role(table: pl.DataFrame, assignment: Any, role: str) -> pl.DataFrame:
    ids = list(assignment.hospitals_in(role))
    if not ids:
        return table.clear()
    return table.filter(pl.col("hospitalid").is_in(ids))


def _matrix(table: pl.DataFrame, feature_columns: list[str]) -> np.ndarray:
    if not feature_columns:
        return np.empty((table.height, 0), dtype=float)
    return (
        table.select(
            [
                pl.col(column).cast(pl.Float64, strict=False).fill_null(float("nan"))
                for column in feature_columns
            ]
        )
        .to_numpy()
        .astype(float)
    )


def run_subgroup_intervals(
    confirmatory_path: str | Path,
    config: dict[str, Any],
    n_boot: int = 1000,
    seed: int | None = None,
    methods: tuple[str, ...] = SUBGROUP_METHODS,
) -> dict[str, Any]:
    payload = json.loads(Path(confirmatory_path).read_text(encoding="utf-8"))
    summary = payload["metadata"]["summary"]
    feature_columns = list(summary["feature_columns"])
    table = pl.DataFrame(payload["rows"]).with_columns(pl.col("hospitalid").cast(pl.String)).sort(
        "hospitalid"
    )
    ids = table["hospitalid"].to_list()
    n_hospitals = len(ids)
    base_seed = int(config["seed"] if seed is None else seed)
    split_cfg = config.get("splits", {})
    n_resplits = int(split_cfg.get("n_resplits", 200))
    assignments = resplit_confirmatory(
        ids,
        ids,
        seed=base_seed,
        n_resplits=n_resplits,
        b_fraction=float(split_cfg.get("b_fraction", 0.35)),
        c_fraction=float(split_cfg.get("c_fraction", 0.40)),
        d_fraction=float(split_cfg.get("d_fraction", 0.25)),
    )
    conformal_cfg = config.get("conformal", {})
    alpha = float(conformal_cfg.get("alpha", 0.10))
    ridge_alpha = float(conformal_cfg.get("ridge_alpha", 1.0))
    source_error = summary.get("source_error")

    subgroup_info: dict[str, dict[str, Any]] = {}
    label_columns: list[str] = []
    for dimension, column in SUBGROUP_DIMENSIONS.items():
        values = table[column].cast(pl.Float64).to_numpy()
        labels, cuts = tertile_labels(values)
        label_column = f"_sub_{dimension}"
        label_columns.append(label_column)
        table = table.with_columns(pl.Series(label_column, labels))
        subgroup_info[dimension] = {
            "column": column,
            "cut_points": cuts,
            "level_counts": {
                level: int(np.sum(labels == index)) for index, level in enumerate(SUBGROUP_LEVELS)
            },
            "mean_e_F": {
                level: float(np.mean(table["e_F"].to_numpy()[labels == index]))
                for index, level in enumerate(SUBGROUP_LEVELS)
            },
        }

    rng = np.random.default_rng(base_seed + 424242)
    buckets: dict[tuple[str, str, int], dict[str, list[float]]] = {}
    for replicate in range(int(n_boot)):
        counts = np.bincount(
            rng.integers(0, n_hospitals, size=n_hospitals), minlength=n_hospitals
        )
        indices = np.repeat(np.arange(n_hospitals), counts)
        boot_table = table[indices.tolist()]
        assignment = assignments[replicate % len(assignments)]
        B = _subset_by_role(boot_table, assignment, "B")
        C = _subset_by_role(boot_table, assignment, "C")
        D = _subset_by_role(boot_table, assignment, "D")
        if B.height == 0 or C.height == 0 or D.height == 0:
            continue
        Z_B = _matrix(B, feature_columns)
        Z_C = _matrix(C, feature_columns)
        Z_D = _matrix(D, feature_columns)
        e_F_B = B["e_F"].to_numpy().astype(float)
        e_F_C = C["e_F"].to_numpy().astype(float)
        e_F_D = D["e_F"].to_numpy().astype(float)
        candidate_methods = build_forecasters(
            feature_columns,
            source_error=float(source_error) if source_error is not None else float(e_F_B.mean()),
            ridge_alpha=ridge_alpha,
        )
        for method in methods:
            forecaster = candidate_methods.get(method)
            if forecaster is None:
                continue
            try:
                certificate = SplitConformalUpper(copy.deepcopy(forecaster), alpha=alpha).fit(
                    Z_B, e_F_B, Z_C, e_F_C
                )
                upper = certificate.predict_upper(Z_D)
            except (ValueError, RuntimeError, KeyError):
                continue
            covered = (e_F_D <= upper).astype(float)
            slack = upper - e_F_D
            for dimension, label_column in zip(
                SUBGROUP_DIMENSIONS, label_columns, strict=True
            ):
                labels = D[label_column].to_numpy()
                for level_index in range(len(SUBGROUP_LEVELS)):
                    mask = labels == level_index
                    if not np.any(mask):
                        continue
                    bucket = buckets.setdefault(
                        (method, dimension, level_index),
                        {"coverage": [], "mean_slack": [], "n_test": []},
                    )
                    bucket["coverage"].append(float(np.mean(covered[mask])))
                    bucket["mean_slack"].append(float(np.mean(slack[mask])))
                    bucket["n_test"].append(int(np.sum(mask)))

    rows: list[dict[str, Any]] = []
    for method in methods:
        for dimension in SUBGROUP_DIMENSIONS:
            for level_index, level in enumerate(SUBGROUP_LEVELS):
                bucket = buckets.get((method, dimension, level_index))
                if bucket is None:
                    continue
                rows.append(
                    {
                        "method": method,
                        "dimension": dimension,
                        "level": level,
                        "n_hospitals_total": int(
                            subgroup_info[dimension]["level_counts"][level]
                        ),
                        "n_test_mean": float(np.mean(bucket["n_test"]))
                        if bucket["n_test"]
                        else None,
                        "coverage": _summarise(bucket["coverage"]),
                        "mean_slack": _summarise(bucket["mean_slack"]),
                    }
                )

    return {
        "schema": "preflight-subgroups-v1",
        "metadata": {
            "dataset": "sivep",
            "stage": "M6_subgroups_exploratory",
            "preregistration_id": summary.get("preregistration_id"),
            "n_hospitals": n_hospitals,
            "n_boot": int(n_boot),
            "seed": base_seed,
            "n_resplits_cycled": n_resplits,
            "alpha": alpha,
            "methods": list(methods),
            "dimensions": subgroup_info,
            "note": (
                "Exploratory post-hoc subgroup analysis of the suppressed hospital-level "
                "confirmatory export; subgroups are fixed tertiles of label-free features; "
                "hospital bootstrap with replacement across the preregistered re-splits."
            ),
        },
        "rows": rows,
    }


def write_subgroup_output(payload: dict[str, Any], export_dir: str | Path) -> Path:
    output_dir = Path(export_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "sivep_subgroups.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/sivep.yaml")
    parser.add_argument("--confirmatory", default="results/agg/sivep_confirmatory.json")
    parser.add_argument("--export-aggregates", default="results/agg")
    parser.add_argument("--n-boot", type=int, default=1000)
    args = parser.parse_args(argv)
    config = load_config(args.config)
    payload = run_subgroup_intervals(args.confirmatory, config, n_boot=args.n_boot)
    path = write_subgroup_output(payload, args.export_aggregates)
    print(f"Wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
