#!/usr/bin/env python3
"""POST HOC development input for the replay method (SIVEP-Gripe 2021; not registered).

Retrains the Study 2 full-view model (or its logistic-regression counterpart) on the 2021
training pool and writes, for every admission at the Study 2 confirmatory hospitals, the
predicted risk and the outcome in admission order. The outcomes were read under OSF uj8gn,
so nothing computed from this file can confirm the new method.

The output holds patient-level rows and stays local: results/tmp/ is git-ignored.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from preflight.adapters import load_sivep_tables  # noqa: E402
from preflight.cohorts import build_sivep_cohort  # noqa: E402
from preflight.config import load_config  # noqa: E402
from preflight.features import build_sivep_view_table, fit_sivep_filler  # noqa: E402
from preflight.models import train_view_model  # noqa: E402

WINDOW = ("2021-01-01", "2021-12-31")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=("lightgbm", "logistic_regression"), required=True)
    kind = parser.parse_args().model
    reg = json.loads((ROOT / "results/phase3/study2_confirmatory.json").read_text("utf-8"))
    config = load_config(ROOT / "configs" / "sivep.yaml")
    seed = int(config["seed"])
    records = load_sivep_tables(ROOT / config["data"]["raw_dir"],
                                dictionary_path=ROOT / config["data"]["dictionary_path"],
                                admission_window=WINDOW).records
    adults = build_sivep_cohort(records, start_date=WINDOW[0], end_date=WINDOW[1])
    del records
    e_reg = {r["hospitalid"]: r["e_F"] for r in reg["hospital_rows"]}
    in_conf = pl.col("hospital_id").cast(pl.String).is_in(list(e_reg))
    source = adults.filter(~in_conf & pl.col("outcome_known"))
    target = adults.filter(in_conf)
    assert source.height == reg["n_source_patients"]
    filler = fit_sivep_filler(source, seed=seed)
    model = train_view_model(build_sivep_view_table(source, filler, view="F"),
                             source.select("record_id", "y_t1"), view="F", seed=seed,
                             model_kind=kind)
    view = build_sivep_view_table(target, filler, view="F")
    assert view["record_id"].to_list() == target["record_id"].to_list()
    out = target.with_columns(pl.Series("p", model.predict_proba(view))).sort(
        "hospital_id", "admission_date", "record_id").select(
        pl.col("hospital_id").cast(pl.String), "p", pl.col("y_t1").cast(pl.Float64).alias("y"))
    if kind == "lightgbm":
        got = dict(out.drop_nulls("y").group_by("hospital_id").agg(
            ((pl.col("y") - pl.col("p")) ** 2).mean().sqrt()).iter_rows())
        diff = max(abs(got[h] - e) for h, e in e_reg.items())
        print("max |e_F - registered| =", diff)
        if not np.isfinite(diff) or diff > 1e-9:
            raise RuntimeError("registered hospital errors not reproduced")
    path = ROOT / "results" / "tmp" / "replay" / f"sivep2021_{kind}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    out.write_parquet(path)
    print(f"Wrote {path}: {out.height} admissions, {out['hospital_id'].n_unique()} hospitals")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
