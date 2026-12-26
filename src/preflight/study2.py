"""Study 2 (Phase 3) confirmatory analysis helpers.

H1: case-mix certificate (RidgeCV, normalised scores) vs the unconditional
conformal bound (constant forecaster, additive scores), target ``e_F``.
H2: CPD added to the case-mix certificate.
H3: CPD dose-response to an injected documentation shift.

``assert_registered`` must pass before any 2021 outcome is loaded.
"""

from __future__ import annotations

import re
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import polars as pl
from scipy.stats import spearmanr

from preflight.baselines import ConstantForecaster
from preflight.conformal import RidgeCVForecaster
from preflight.disagreement import clinical_practice_disagreement
from preflight.evaluation import evaluate_resplits
from preflight.metrics import patient_weighted_auroc
from preflight.phase3 import normalised_sample_scale
from preflight.splits import RoleAssignment

RIDGE_ALPHAS = (0.5, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0)
FEATURES = ("case_mix_age", "case_mix_sex_male", "mean_p", "cpd_rms", "cpd_rank_disagreement")
PREREG_TAG = "phase3-prereg"
REGISTRATION = Path("paper/phase3_osf_registration.md")
MIN_COVERAGE = 0.88
OSF_ID = re.compile(r"^[a-z0-9]{5}$")


FREEZE_LINE = re.compile(r"Frozen code: commit `([0-9a-f]{40})`")
OSF_LINE = re.compile(r"^- OSF ID: .*?osf\.io/([a-z0-9]{5})", re.MULTILINE)
FROZEN_PATHS = ("src", "scripts", "configs", "results/phase3/study2_hospital_lists.json")
PLACEHOLDER_ID = "xxxxx"


def _git(root: Path, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True)


def assert_registered(
    osf_id: str | None,
    root: Path,
    check_git: bool = True,
    corrected: bool = False,
    tag: str = PREREG_TAG,
    registration: Path = REGISTRATION,
) -> str:
    """Refuse to continue unless the registration is tagged and the code is frozen.

    Reads ``registration`` from the git tag ``tag`` (the working-tree file when
    ``check_git`` is False, for tests), requires ``osf.io/<id>`` in it, and
    requires every path in ``FROZEN_PATHS`` at HEAD and in the working tree to
    equal the code-freeze commit the registration names. Returns that commit.
    ``corrected`` (a logged code fix after the registered run) skips only the
    frozen-path check; the caller records the diff.
    """
    if not osf_id or not OSF_ID.match(osf_id) or osf_id == PLACEHOLDER_ID:
        raise PermissionError("A valid OSF registration ID is required")
    if check_git:
        shown = _git(root, "show", f"{tag}:{registration.as_posix()}")
        if shown.returncode != 0:
            raise PermissionError(f"git tag {tag} or its registration file is missing")
        text = shown.stdout
    else:
        text = (root / registration).read_text(encoding="utf-8")
    recorded = OSF_LINE.search(text)
    if recorded is None or recorded.group(1) != osf_id:
        raise PermissionError(f"The OSF ID line of {registration} does not record osf.io/{osf_id}")
    freeze = FREEZE_LINE.search(text)
    if freeze is None:
        raise PermissionError("Registration names no code-freeze commit")
    sha = freeze.group(1)
    if check_git and not corrected:
        changed = _git(root, "diff", "--quiet", sha, "HEAD", "--", *FROZEN_PATHS).returncode
        dirty = _git(root, "status", "--porcelain", "--", *FROZEN_PATHS).stdout.strip()
        if changed != 0 or dirty:
            raise PermissionError(f"Frozen paths differ from code-freeze commit {sha}")
    return sha


def ridge(indices: list[int]) -> RidgeCVForecaster:
    return RidgeCVForecaster(feature_indices=indices, max_features=8, ridge_alphas=RIDGE_ALPHAS)


def certificate_frame(
    table: pl.DataFrame, resplits: Sequence[RoleAssignment], source_error: float
) -> pl.DataFrame:
    """Per re-split mean slack and coverage of the H1/H2 methods (wide frame)."""
    common = dict(h3=False, run_scope=False, target_col="e_F")
    add, _, _ = evaluate_resplits(
        table, resplits, FEATURES,
        methods={"unconditional": ConstantForecaster(source_error)}, **common,
    )
    nrm, _, _ = evaluate_resplits(
        table, resplits, FEATURES,
        methods={
            "constant_normalised": ConstantForecaster(source_error),
            "case_mix": ridge([0, 1, 2]),
            "case_mix_cpd": ridge([0, 1, 2, 3, 4]),
        },
        normalised_scale_fn=normalised_sample_scale, **common,
    )
    frame = pl.concat([add, nrm], how="diagonal_relaxed")
    return frame.pivot(on="method", index="resplit", values=["mean_slack", "coverage"])


def paired(frame: pl.DataFrame, a: str, b: str) -> float:
    return float((frame[f"mean_slack_{a}"] - frame[f"mean_slack_{b}"]).mean())


def paired_bootstrap(
    table: pl.DataFrame,
    resplits: Sequence[RoleAssignment],
    source_error: float,
    n_boot: int,
    splits_per_replicate: int,
    seed: int,
) -> dict[str, dict[str, float]]:
    """Hospital bootstrap of the H1 and H2 paired slack differences.

    Copies of one hospital keep that hospital's role in every re-split.
    """
    rng = np.random.default_rng(seed + 77)
    ids = table["hospitalid"].to_list()
    draws: dict[str, list[float]] = {"h1": [], "h2": []}
    for _ in range(n_boot):
        idx = rng.integers(0, len(ids), size=len(ids)).tolist()
        new_ids = [f"B{k}_{ids[i]}" for k, i in enumerate(idx)]
        sub = table[idx].with_columns(pl.Series("hospitalid", new_ids))
        remapped = [
            RoleAssignment(
                roles={n: sp.roles[ids[i]] for n, i in zip(new_ids, idx, strict=True)},
                seed=sp.seed,
            )
            for sp in resplits[:splits_per_replicate]
        ]
        f = certificate_frame(sub, remapped, source_error)
        draws["h1"].append(paired(f, "case_mix", "unconditional"))
        draws["h2"].append(paired(f, "case_mix_cpd", "case_mix"))
    out = {}
    for key, values in draws.items():
        arr = np.asarray(values)
        out[key] = {
            "sd": float(arr.std(ddof=1)),
            "ci_low": float(np.quantile(arr, 0.025)),
            "ci_high": float(np.quantile(arr, 0.975)),
        }
    return out


def hospital_metrics(records: pl.DataFrame, p_f: np.ndarray, p_c: np.ndarray) -> pl.DataFrame:
    """Per-hospital error, AUROC, CPD and label-free risk summaries."""
    frame = records.select("hospital_id", "y_t1").with_columns(
        pl.Series("p_F", p_f), pl.Series("p_C", p_c)
    )
    rows = []
    for (h,), g in frame.group_by("hospital_id"):
        y, f, c = g["y_t1"].to_numpy(), g["p_F"].to_numpy(), g["p_C"].to_numpy()
        rows.append(
            {
                "hospitalid": str(h),
                "e_F": float(np.sqrt(np.mean((y - f) ** 2))),
                "e_C": float(np.sqrt(np.mean((y - c) ** 2))),
                "brier_F": float(np.mean((y - f) ** 2)),
                "auroc_F": patient_weighted_auroc(y, f),
                "cpd_rms_direct": clinical_practice_disagreement(f, c).rms,
                "mean_p_F": float(f.mean()),
                "self_conf_F": float(np.sqrt(np.mean(f * (1 - f)))),
            }
        )
    return pl.DataFrame(rows)


def dose_response(
    before: pl.DataFrame, after: pl.DataFrame, strengths: Mapping[str, float]
) -> dict[str, float]:
    """H3: Spearman of shift strength with the change in hospital CPD."""
    delta = before.join(after, on="hospitalid", suffix="_shift").with_columns(
        pl.col("hospitalid").replace_strict(dict(strengths), default=0.0).alias("strength")
    )
    change = {
        name: (delta[f"{col}_shift"] - delta[col]).to_numpy()
        for name, col in (
            ("cpd_rms", "cpd_rms_direct"),
            ("mean_p", "mean_p_F"),
            ("self_confidence", "self_conf_F"),
            ("e_F", "e_F"),
        )
    }
    s = delta["strength"].to_numpy()
    rho = {k: spearmanr(s, v) for k, v in change.items()}
    track = spearmanr(change["cpd_rms"], change["e_F"])
    return {
        "spearman_strength_delta_cpd": float(rho["cpd_rms"].statistic),
        "p_value": float(rho["cpd_rms"].pvalue),
        "spearman_strength_delta_mean_p": float(rho["mean_p"].statistic),
        "spearman_strength_delta_self_confidence": float(rho["self_confidence"].statistic),
        "spearman_strength_delta_e_F": float(rho["e_F"].statistic),
        "spearman_delta_cpd_delta_e_F": float(track.statistic),
        "spearman_delta_cpd_delta_e_F_p": float(track.pvalue),
    }
