"""Small GRU robustness check for the T2 CinC 2019 cross-system evaluation.

The GRU consumes causal 24-hour hourly sequences (C/V/F channels) and, for the
F view, the practice-signal feature block; it is standardised and calibrated on
source patients only, then evaluated on the target system. Results are merged
into ``results/agg/cinc2019_cross_system.json`` as additional robustness rows.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from preflight.adapters import CINC_CLINICAL_SERIES, load_cinc2019_tables
from preflight.cohorts import build_cinc_windows
from preflight.config import load_config
from preflight.disagreement import clinical_practice_disagreement
from preflight.features import (
    CINC_LOOKBACK_HOURS,
    build_cinc_feature_tables_vectorised,
    build_cinc_sequence_matrix,
    fit_cinc_gap_filler,
)
from preflight.metrics import (
    observed_expected_ratio,
    patient_weighted_auroc,
    patient_weighted_brier,
    patient_weighted_mean,
)
from preflight.models import PlattCalibrator
from preflight.report import export_aggregates_json

GRU_HIDDEN_SIZE = 16
GRU_EPOCHS = 20
GRU_BATCH_SIZE = 2048
GRU_LEARNING_RATE = 1e-3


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


def _metrics(y: np.ndarray, p: np.ndarray, ids: np.ndarray) -> dict[str, Any]:
    brier = patient_weighted_brier(y, p, ids)
    return {
        "auroc": _jsonable(patient_weighted_auroc(y, p, ids)),
        "brier": _jsonable(brier),
        "rmse": _jsonable(float(np.sqrt(max(brier, 0.0)))),
        "oe_ratio": _jsonable(observed_expected_ratio(y, p, ids)),
        "mean_p": _jsonable(patient_weighted_mean(p, ids)),
        "event_rate": _jsonable(patient_weighted_mean(y, ids)),
    }


def _patient_masks(record_ids: np.ndarray, seed: int, calibration_fraction: float):
    patients = np.unique(record_ids)
    rng = np.random.default_rng(int(seed))
    shuffled = patients[rng.permutation(patients.size)]
    n_cal = max(1, int(round(float(calibration_fraction) * shuffled.size)))
    n_cal = min(n_cal, shuffled.size - 1)
    cal_patients = shuffled[:n_cal]
    cal_mask = np.isin(record_ids, cal_patients)
    return ~cal_mask, cal_mask


def _fit_standardiser(values: np.ndarray, fit_mask: np.ndarray, axes: tuple[int, ...]):
    count = int(fit_mask.sum())
    total = None
    total_sq = None
    indices = np.where(fit_mask)[0]
    step = 20000
    for start in range(0, indices.size, step):
        chunk = values[indices[start : start + step]].astype(np.float64, copy=False)
        chunk_sum = chunk.sum(axis=axes)
        chunk_sq = (chunk * chunk).sum(axis=axes)
        if total is None:
            total = chunk_sum
            total_sq = chunk_sq
        else:
            total += chunk_sum
            total_sq += chunk_sq
    n = max(count * (int(np.prod([values.shape[a] for a in axes])) if axes else 1), 1)
    mean = total / n
    variance = np.maximum(total_sq / n - mean * mean, 1e-12)
    std = np.sqrt(variance)
    return mean.astype(np.float32), std.astype(np.float32)


def _train_and_predict_gru(
    sequences: np.ndarray,
    static: np.ndarray,
    practice: np.ndarray | None,
    labels: np.ndarray,
    fit_mask: np.ndarray,
    cal_mask: np.ndarray,
    target_sequences: np.ndarray,
    target_static: np.ndarray,
    target_practice: np.ndarray | None,
    seed: int,
    hidden_size: int = GRU_HIDDEN_SIZE,
    epochs: int = GRU_EPOCHS,
    batch_size: int = GRU_BATCH_SIZE,
    learning_rate: float = GRU_LEARNING_RATE,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit one small GRU on source fit patients and return calibrated predictions."""
    import torch
    import torch.nn as nn

    torch.manual_seed(int(seed))
    torch.set_num_threads(4)

    seq_mean, seq_std = _fit_standardiser(sequences, fit_mask, (0, 1))
    sequences = ((sequences - seq_mean.reshape(1, 1, -1)) / seq_std.reshape(1, 1, -1)).astype(
        np.float32
    )
    static_mean, static_std = _fit_standardiser(static, fit_mask, (0,))
    static = ((static - static_mean) / static_std).astype(np.float32)
    target_sequences = (
        (target_sequences - seq_mean.reshape(1, 1, -1)) / seq_std.reshape(1, 1, -1)
    ).astype(np.float32)
    target_static = ((target_static - static_mean) / static_std).astype(np.float32)
    if practice is not None:
        practice_mean, practice_std = _fit_standardiser(practice, fit_mask, (0,))
        practice = ((practice - practice_mean) / practice_std).astype(np.float32)
        target_practice = ((target_practice - practice_mean) / practice_std).astype(np.float32)

    class SmallGRU(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gru = nn.GRU(
                input_size=int(sequences.shape[2]),
                hidden_size=int(hidden_size),
                num_layers=1,
                batch_first=True,
            )
            practice_dim = 0 if practice is None else int(practice.shape[1])
            head_in = int(hidden_size + static.shape[1] + practice_dim)
            self.head = nn.Linear(head_in, 1)

        def forward(self, seq, stat, prac=None):
            output, _ = self.gru(seq)
            last = output[:, -1, :]
            parts = [last, stat]
            if prac is not None:
                parts.append(prac)
            return self.head(torch.cat(parts, dim=1)).squeeze(1)

    model = SmallGRU()
    optimiser = torch.optim.Adam(model.parameters(), lr=float(learning_rate))
    loss_fn = nn.BCEWithLogitsLoss()
    fit_indices = np.where(fit_mask)[0]
    y_float = labels.astype(np.float32)

    def _raw_predictions(seq_arr, stat_arr, prac_arr) -> np.ndarray:
        model.eval()
        outputs = np.empty(seq_arr.shape[0], dtype=float)
        with torch.no_grad():
            for start in range(0, seq_arr.shape[0], 4096):
                end = min(start + 4096, seq_arr.shape[0])
                logits = model(
                    torch.from_numpy(seq_arr[start:end]),
                    torch.from_numpy(stat_arr[start:end]),
                    None if prac_arr is None else torch.from_numpy(prac_arr[start:end]),
                )
                outputs[start:end] = torch.sigmoid(logits).numpy()
        return outputs

    for epoch in range(1, int(epochs) + 1):
        rng = np.random.default_rng(int(seed) + 101 * epoch)
        permutation = fit_indices[rng.permutation(fit_indices.size)]
        model.train()
        for start in range(0, permutation.size, int(batch_size)):
            batch = permutation[start : start + int(batch_size)]
            seq_batch = torch.from_numpy(sequences[batch])
            stat_batch = torch.from_numpy(static[batch])
            prac_batch = None if practice is None else torch.from_numpy(practice[batch])
            y_batch = torch.from_numpy(y_float[batch])
            logits = model(seq_batch, stat_batch, prac_batch)
            loss = loss_fn(logits, y_batch)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()

    raw_source = _raw_predictions(sequences, static, practice)
    raw_target = _raw_predictions(target_sequences, target_static, target_practice)
    calibrator = PlattCalibrator().fit(raw_source[cal_mask], labels[cal_mask].astype(int))
    return calibrator.transform(raw_source), calibrator.transform(raw_target)


def _practice_columns(f_table: pl.DataFrame) -> list[str]:
    keys = {"record_id", "hospitalid", "prediction_hour", "y_t2"}
    return [
        column
        for column in f_table.columns
        if column not in keys
        and (
            column.endswith(("_count", "_median_interval", "_time_since_last", "_missing"))
            or column in ("total_measurement_count", "measurement_rate")
        )
    ]


def _align_practice(
    f_table: pl.DataFrame, keys: pl.DataFrame, columns: list[str]
) -> np.ndarray:
    if not columns:
        return np.zeros((keys.height, 0), dtype=np.float32)
    joined = keys.select("record_id", "prediction_hour").join(
        f_table.select("record_id", "prediction_hour", *columns),
        on=["record_id", "prediction_hour"],
        how="left",
    )
    expressions = [
        pl.col(column).cast(pl.Float64, strict=False).fill_null(0.0)
        for column in columns
    ]
    return joined.select(expressions).to_numpy().astype(np.float32)


def run_gru_robustness(
    raw_dir: str | Path,
    config: dict[str, Any],
    export_path: str | Path,
    epochs: int = GRU_EPOCHS,
    hidden_size: int = GRU_HIDDEN_SIZE,
) -> dict[str, Any]:
    import torch

    payload = json.loads(Path(export_path).read_text(encoding="utf-8"))
    metadata = payload["metadata"]
    rows = payload["rows"]
    data_cfg = config["data"]
    systems = [str(s).upper() for s in data_cfg.get("systems", ["A", "B"])]
    tables = load_cinc2019_tables(raw_dir, systems=tuple(systems))
    windows = build_cinc_windows(
        tables.timeseries, min_hour=int(data_cfg.get("min_hour", 6))
    )
    seed = int(config["seed"])
    lookback = int(config.get("features", {}).get("lookback_hours", CINC_LOOKBACK_HOURS))
    calibration_fraction = float(config.get("models", {}).get("calibration_fraction", 0.30))
    directions = [(systems[0], systems[1]), (systems[1], systems[0])]
    rows = [row for row in rows if row.get("model_kind") != "gru"]
    for direction_index, (source_system, target_system) in enumerate(directions):
        key = f"{source_system}_to_{target_system}"
        summary = metadata["directions"][key]
        source_timeseries = tables.timeseries.filter(pl.col("hospitalid") == source_system)
        source_patients = tables.patients.filter(pl.col("hospitalid") == source_system)
        source_windows = windows.filter(pl.col("hospitalid") == source_system)
        target_timeseries = tables.timeseries.filter(pl.col("hospitalid") == target_system)
        target_patients = tables.patients.filter(pl.col("hospitalid") == target_system)
        target_windows = windows.filter(pl.col("hospitalid") == target_system)
        filler = fit_cinc_gap_filler(source_timeseries, source_patients, seed=seed)

        source_f = build_cinc_feature_tables_vectorised(
            source_timeseries,
            source_windows,
            source_patients,
            filler,
            views=("F",),
            lookback_hours=lookback,
        )["F"]
        target_f = build_cinc_feature_tables_vectorised(
            target_timeseries,
            target_windows,
            target_patients,
            filler,
            views=("F",),
            lookback_hours=lookback,
        )["F"]
        practice_columns = _practice_columns(source_f)
        source_sequences, source_static, source_keys, series = build_cinc_sequence_matrix(
            source_timeseries, source_windows, source_patients, filler, lookback_hours=lookback
        )
        target_sequences, target_static, target_keys, _ = build_cinc_sequence_matrix(
            target_timeseries, target_windows, target_patients, filler, lookback_hours=lookback
        )
        source_practice = _align_practice(source_f, source_keys, practice_columns)
        target_practice = _align_practice(target_f, target_keys, practice_columns)
        labels = source_keys["y_t2"].cast(pl.Int64).to_numpy()
        record_ids = source_keys["record_id"].cast(pl.Int64).to_numpy()
        fit_mask, cal_mask = _patient_masks(record_ids, seed, calibration_fraction)
        clinical_indices = [
            series.index(variable) for variable in CINC_CLINICAL_SERIES if variable in series
        ]
        view_inputs = {
            "C": (
                source_sequences[:, :, clinical_indices],
                target_sequences[:, :, clinical_indices],
                None,
                None,
            ),
            "V": (source_sequences, target_sequences, None, None),
            "F": (source_sequences, target_sequences, source_practice, target_practice),
        }
        target_y = target_keys["y_t2"].cast(pl.Float64).to_numpy()
        target_ids = target_keys["record_id"].cast(pl.Int64).to_numpy()
        target_gru: dict[str, Any] = {}
        source_gru: dict[str, Any] = {}
        predictions: dict[str, np.ndarray] = {}
        for view_index, view in enumerate(("C", "V", "F")):
            source_seq_view, target_seq_view, source_prac, target_prac = view_inputs[view]
            raw_source, raw_target = _train_and_predict_gru(
                source_seq_view,
                source_static,
                source_prac,
                labels,
                fit_mask,
                cal_mask,
                target_seq_view,
                target_static,
                target_prac,
                seed=seed + 100 * direction_index + 10 * view_index,
                hidden_size=hidden_size,
                epochs=epochs,
            )
            predictions[view] = raw_target
            metrics = _metrics(target_y, raw_target, target_ids)
            if view == "F":
                cpd = clinical_practice_disagreement(
                    raw_target, predictions["C"], patient_ids=target_ids
                )
                metrics.update(cpd.as_dict())
            target_gru[view] = metrics
            source_gru[view] = _metrics(
                labels.astype(float), raw_source, record_ids
            )
            rows.append(
                {
                    "source_system": source_system,
                    "target_system": target_system,
                    "n_patients": int(target_keys["record_id"].n_unique()),
                    "n_windows": int(target_keys.height),
                    "condition": "baseline",
                    "family": "baseline",
                    "strength": 0.0,
                    "view": view,
                    "model_kind": "gru",
                    "auroc": metrics["auroc"],
                    "brier": metrics["brier"],
                    "rmse": metrics["rmse"],
                    "oe_ratio": metrics["oe_ratio"],
                    "cpd_rms": metrics.get("cpd_rms"),
                }
            )
        summary["target_gru"] = target_gru
        summary["source_apparent_gru"] = source_gru
        del source_f, target_f, source_sequences, target_sequences, source_practice, target_practice
    metadata["gru_status"] = "completed"
    metadata["torch_version"] = torch.__version__
    metadata["gru_architecture"] = {
        "hidden_size": int(hidden_size),
        "epochs": int(epochs),
        "batch_size": int(GRU_BATCH_SIZE),
        "learning_rate": float(GRU_LEARNING_RATE),
        "sequence_length_hours": int(lookback),
        "inputs": (
            "hourly gap-filled series; C=8 clinical channels, V=all 33 channels, "
            "F=all 33 channels plus F practice feature block"
        ),
        "calibration": "Platt on held-out source patients",
    }
    payload["rows"] = rows
    payload["metadata"] = metadata
    export_aggregates_json(rows, export_path, metadata=metadata)
    return payload


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/cinc2019.yaml")
    parser.add_argument("--raw-dir", default=None)
    parser.add_argument("--export", default="results/agg/cinc2019_cross_system.json")
    parser.add_argument("--epochs", type=int, default=GRU_EPOCHS)
    parser.add_argument("--hidden-size", type=int, default=GRU_HIDDEN_SIZE)
    args = parser.parse_args(argv)
    config = load_config(args.config)
    raw_dir = args.raw_dir or config["data"].get("raw_dir", "data/raw/cinc2019")
    payload = run_gru_robustness(
        raw_dir,
        config,
        args.export,
        epochs=args.epochs,
        hidden_size=args.hidden_size,
    )
    for key, direction in payload["metadata"]["directions"].items():
        print(key, direction["target_gru"])
    print(f"Updated {args.export}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
