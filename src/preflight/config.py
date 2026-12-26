"""Configuration loading and validation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

REQUIRED_SECTIONS = ("data", "eligibility", "splits", "conformal", "synthetic")


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML configuration and validate its top-level structure."""
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Configuration must be a mapping: {config_path}")
    missing = [section for section in REQUIRED_SECTIONS if section not in config]
    if missing:
        raise ValueError(f"Configuration missing sections {missing}: {config_path}")
    if "seed" not in config:
        raise ValueError(f"Configuration missing fixed seed: {config_path}")
    alpha = float(config["conformal"]["alpha"])
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"conformal.alpha must be in (0, 1), got {alpha}")
    fractions = config["splits"]
    confirmatory_fraction = float(fractions["confirmatory_fraction"])
    development_fraction = float(fractions["development_fraction"])
    if abs(confirmatory_fraction + development_fraction - 1.0) > 1e-9:
        raise ValueError("splits development_fraction + confirmatory_fraction must equal 1")
    bcd_sum = sum(float(fractions[key]) for key in ("b_fraction", "c_fraction", "d_fraction"))
    if abs(bcd_sum - 1.0) > 1e-9:
        raise ValueError("splits b_fraction + c_fraction + d_fraction must equal 1")
    return config
