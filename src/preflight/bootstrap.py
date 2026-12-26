"""Hospital-bootstrap intervals for the Study 1 confirmatory results.

Re-splits are not independent because the same hospitals appear across them.
This module resamples hospitals with replacement (copies of one hospital keep
the same B/C/D role) across the 200 preregistered re-splits and recomputes the
certificate metrics, H1 slack difference, H2 delta R^2 and H3 worst-decile
difference. It reads only the suppressed hospital-level aggregate export.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from preflight.config import load_config
from preflight.evaluation import evaluate_h1, evaluate_h2, evaluate_h3, evaluate_resplits
from preflight.splits import resplit_confirmatory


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


def run_hospital_bootstrap(
    confirmatory_path: str | Path,
    config: dict[str, Any],
    n_boot: int = 1000,
    seed: int | None = None,
) -> dict[str, Any]:
    payload = json.loads(Path(confirmatory_path).read_text(encoding="utf-8"))
    summary = payload["metadata"]["summary"]
    rows = payload["rows"]
    features = list(summary["feature_columns"])
    table = pl.DataFrame(rows).with_columns(pl.col("hospitalid").cast(pl.String)).sort(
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
    source_error = summary.get("source_error")
    method_kwargs = dict(
        alpha=alpha,
        ridge_alpha=float(conformal_cfg.get("ridge_alpha", 1.0)),
        h3_alpha=float(conformal_cfg.get("h3_alpha", alpha / 2.0)),
        min_calibration_hospitals_h3=int(
            conformal_cfg.get("min_calibration_hospitals_h3", 19)
        ),
        deployment_max_error=float(conformal_cfg.get("deployment_max_error", 0.30)),
        source_auroc=summary.get("source_auroc"),
        source_error=float(source_error) if source_error is not None else None,
        scope_threshold=float(conformal_cfg.get("scope_threshold", 0.05)),
    )
    rng = np.random.default_rng(base_seed + 424242)
    method_values: dict[str, dict[str, list[float]]] = {}
    h1_delta: list[float] = []
    h1_supported: list[float] = []
    h2_delta: list[float] = []
    h2_supported: list[float] = []
    h3_delta: list[float] = []
    for replicate in range(int(n_boot)):
        counts = np.bincount(
            rng.integers(0, n_hospitals, size=n_hospitals), minlength=n_hospitals
        )
        indices = np.repeat(np.arange(n_hospitals), counts)
        boot_table = table[indices.tolist()]
        assignment = assignments[replicate % len(assignments)]
        method_frame, method_summary, h3_frame = evaluate_resplits(
            boot_table, [assignment], features, **method_kwargs
        )
        if method_summary.is_empty():
            continue
        for row in method_summary.iter_rows(named=True):
            method = str(row["method"])
            bucket = method_values.setdefault(
                method, {"coverage": [], "mean_slack": [], "flagging_auroc": []}
            )
            for key in ("coverage", "mean_slack", "flagging_auroc"):
                value = row.get(key)
                if value is not None and np.isfinite(float(value)):
                    bucket[key].append(float(value))
        h1 = evaluate_h1(method_summary, alpha=alpha)
        if "delta_slack_cpd_minus_best" in h1:
            h1_delta.append(float(h1["delta_slack_cpd_minus_best"]))
            h1_supported.append(1.0 if h1.get("supported") else 0.0)
        h2 = evaluate_h2(boot_table)
        if "delta_r2" in h2:
            h2_delta.append(float(h2["delta_r2"]))
            h2_supported.append(1.0 if h2.get("supported") else 0.0)
        h3 = evaluate_h3(h3_frame)
        if "delta_vs_best_fixed" in h3:
            h3_delta.append(float(h3["delta_vs_best_fixed"]))

    method_rows = []
    for method in sorted(method_values):
        bucket = method_values[method]
        method_rows.append(
            {
                "method": method,
                "coverage": _summarise(bucket["coverage"]),
                "mean_slack": _summarise(bucket["mean_slack"]),
                "flagging_auroc": _summarise(bucket["flagging_auroc"]),
            }
        )
    return {
        "schema": "preflight-bootstrap-v1",
        "metadata": {
            "dataset": "sivep",
            "stage": "M6_bootstrap",
            "preregistration_id": summary.get("preregistration_id"),
            "n_hospitals": n_hospitals,
            "n_boot": int(n_boot),
            "seed": base_seed,
            "n_resplits_cycled": n_resplits,
            "alpha": alpha,
            "note": (
                "Hospital bootstrap with replacement across the preregistered "
                "re-splits; copies of a hospital keep one B/C/D role."
            ),
            "h1_delta_slack_cpd_minus_case_mix": _summarise(h1_delta),
            "h1_supported_fraction": _summarise(h1_supported),
            "h2_delta_r2": _summarise(h2_delta),
            "h2_supported_fraction": _summarise(h2_supported),
            "h3_delta_vs_best_fixed": _summarise(h3_delta),
        },
        "rows": method_rows,
    }


def write_bootstrap_output(payload: dict[str, Any], export_dir: str | Path) -> Path:
    output_dir = Path(export_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "sivep_bootstrap.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/sivep.yaml")
    parser.add_argument(
        "--confirmatory",
        default="results/agg/sivep_confirmatory.json",
    )
    parser.add_argument("--export-aggregates", default="results/agg")
    parser.add_argument("--n-boot", type=int, default=1000)
    args = parser.parse_args(argv)
    config = load_config(args.config)
    payload = run_hospital_bootstrap(
        args.confirmatory, config, n_boot=args.n_boot
    )
    path = write_bootstrap_output(payload, args.export_aggregates)
    print(f"Wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
