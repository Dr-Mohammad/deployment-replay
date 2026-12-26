"""Command-line entry point for PreFlight (open-data edition).

``configs/sivep.yaml`` and ``configs/cinc2019.yaml`` run the open-data adapters
when raw files (and, for SIVEP, the data dictionary) are in ``data/raw/``;
otherwise they stop with the relevant Gate G0 message.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from preflight.adapters import GateG0Error, has_cinc2019_data, has_sivep_data
from preflight.config import load_config
from preflight.pipeline import (
    run_sivep_development_analysis,
    summarise_cinc,
    summarise_sivep,
)
from preflight.report import export_aggregates_json


def _run_sivep(config: dict[str, Any], export_dir: str | Path, stage: str = "summary") -> Path:
    data_cfg = config["data"]
    raw_dir = Path(str(data_cfg.get("raw_dir", "data/raw/sivep")))
    if not has_sivep_data(raw_dir):
        raise SystemExit(
            f"Gate G0: SIVEP-Gripe CSV files not found in {raw_dir}. "
            "Download the open SRAG 2021-2023 files from OpenDATASUS into data/raw/sivep/ "
            "and place the data dictionary in data/raw/ before running."
        )
    dictionary_path = data_cfg.get("dictionary_path")
    try:
        if stage == "development":
            summary, hospital_rows = run_sivep_development_analysis(
                raw_dir, config, dictionary_path=dictionary_path
            )
            filename = "sivep_development.json"
            milestone = "M4"
            note = (
                "Open SIVEP-Gripe development hospitals only; confirmatory set untouched "
                "until OSF preregistration."
            )
        else:
            summary, hospital_rows = summarise_sivep(
                raw_dir, config, dictionary_path=dictionary_path
            )
            filename = "sivep_summary.json"
            milestone = "M3"
            note = "Open SIVEP-Gripe data only; code check, not a scientific result."
    except GateG0Error as exc:
        raise SystemExit(f"Gate G0: {exc}") from exc
    output_path = Path(export_dir) / filename
    export_aggregates_json(
        hospital_rows,
        output_path,
        metadata={
            "open_data_only": True,
            "dataset": "sivep",
            "milestone": milestone,
            "note": note,
            "summary": summary,
        },
    )
    print(json.dumps(summary, indent=2, sort_keys=True, default=str))
    return output_path


def _run_cinc(config: dict[str, Any], export_dir: str | Path) -> Path:
    data_cfg = config["data"]
    raw_dir = Path(str(data_cfg.get("raw_dir", "data/raw/cinc2019")))
    if not has_cinc2019_data(raw_dir):
        raise SystemExit(
            f"CinC 2019 system directories (training_setA, training_setB) with .psv files "
            f"not found in {raw_dir}. Download the open PhysioNet/CinC Challenge 2019 "
            "training data into data/raw/cinc2019/ before running."
        )
    summary, system_rows = summarise_cinc(raw_dir, config)
    output_path = Path(export_dir) / "cinc2019_summary.json"
    export_aggregates_json(
        system_rows,
        output_path,
        metadata={
            "open_data_only": True,
            "dataset": "cinc2019",
            "milestone": "M6",
            "note": "Open CinC 2019 data only; two systems, not a scientific result.",
            "summary": summary,
        },
    )
    print(json.dumps(summary, indent=2, sort_keys=True, default=str))
    return output_path


def run_command(
    config_path: str | Path,
    export_dir: str | Path = "results/agg",
    stage: str = "summary",
) -> Path:
    """Validate config, dispatch on data mode and write suppressed aggregates."""
    config = load_config(config_path)
    mode = str(config["data"]["mode"])
    if mode == "sivep":
        return _run_sivep(config, export_dir, stage=stage)
    if mode == "cinc2019":
        return _run_cinc(config, export_dir)
    raise SystemExit(f"Unsupported data mode {mode!r}; expected sivep or cinc2019.")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="preflight", description="PreFlight research pipeline")
    subparsers = parser.add_subparsers(dest="command", required=True)
    run_parser = subparsers.add_parser("run", help="run a configured pipeline")
    run_parser.add_argument("--config", required=True, help="path to YAML configuration")
    run_parser.add_argument(
        "--export-aggregates",
        default="results/agg",
        help="directory for suppressed aggregate exports (default: results/agg)",
    )
    run_parser.add_argument(
        "--stage",
        choices=("summary", "development"),
        default="summary",
        help="SIVEP stage: Gate G0/G1 summary (default) or M4 development-hospital analysis",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "run":
        run_command(
            config_path=args.config,
            export_dir=args.export_aggregates,
            stage=args.stage,
        )
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
