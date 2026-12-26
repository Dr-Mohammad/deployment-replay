"""Phase 3 architectural extensions: normalised RidgeCV, calibration-invariant
targets, power analysis and practice-regime benchmark helpers.

None of the functions here touch frozen Study 1 confirmatory SIVEP outputs or
credentialed datasets. Real-data Phase 3 configs enforce OSF registration
before outcome loading under the authors' plan.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl
from scipy.special import expit
from sklearn.metrics import roc_auc_score

from preflight.baselines import NON_CPD_METHODS, build_forecasters
from preflight.conformal import DEFAULT_RIDGE_CV_ALPHAS, RidgeCVForecaster
from preflight.disagreement import clinical_practice_disagreement
from preflight.evaluation import (
    evaluate_g3_cpd_gain,
    evaluate_h1,
    evaluate_h2,
    evaluate_h3,
    evaluate_resplits,
)
from preflight.metrics import (
    hospital_error,
    intercept_recalibrated_brier,
    observed_expected_ratio,
    patient_weighted_mean,
    worst_decile_mean,
)
from preflight.splits import RoleAssignment, resplit_confirmatory

PHASE3_BASELINE_WITH_MEAN_P: tuple[str, ...] = (
    "mean_p_variance",
    "mean_p",
    "case_mix_age",
    "case_mix_sex_male",
    "case_mix_comorbidity_burden",
)
PHASE3_CPD_COLUMNS: tuple[str, ...] = (
    "cpd_rms",
    "cpd_rank_disagreement",
    "cpd_jaccard_top10",
)


def normalised_sample_scale(
    patient_counts: np.ndarray | Sequence[float] | pl.DataFrame,
    numerator: float = 10.0,
    min_patients: float = 10.0,
) -> np.ndarray:
    """Positive heteroskedastic conformal scale ``1 + c / sqrt(max(n, floor))``."""
    if isinstance(patient_counts, pl.DataFrame):
        if "patient_count" not in patient_counts.columns:
            raise ValueError("hospital table missing 'patient_count' for normalised scaling")
        counts = patient_counts["patient_count"].to_numpy().astype(float)
    else:
        counts = np.asarray(patient_counts, dtype=float).reshape(-1)
    if counts.size == 0:
        raise ValueError("patient_counts must be non-empty")
    if numerator < 0.0 or min_patients <= 0.0:
        raise ValueError("numerator must be >= 0 and min_patients must be > 0")
    clipped = np.where(np.isfinite(counts) & (counts >= min_patients), counts, min_patients)
    return 1.0 + float(numerator) / np.sqrt(clipped)


def minimum_detectable_difference_from_n(
    base_ci_width: float,
    base_n: int,
    target_n: int,
) -> float:
    """Scale empirical paired-difference 95% CI half-width by ``sqrt(base_n / target_n)``."""
    if base_ci_width <= 0.0 or base_n < 1 or target_n < 1:
        raise ValueError("base_ci_width, base_n and target_n must be positive")
    return 0.5 * float(base_ci_width) * float(np.sqrt(base_n / target_n))


@dataclass(frozen=True)
class Phase3RegimeSpec:
    """Generative parameters calibrated to SIVEP residual scales and CinC F-vs-C shifts."""

    name: str
    n_hospitals: int = 400
    practice_shift_sd: float = 0.70
    prevalence_shift_sd: float = 0.45
    practice_weight_in_f: float = 1.05
    source_practice_informativeness: float = 0.55
    case_mix_sd: float = 0.28
    unobs_noise_sd: float = 0.012
    min_patients: int = 300
    max_patients: int = 2200
    seed: int = 20261220


def generate_phase3_calibrated_hospitals(spec: Phase3RegimeSpec) -> tuple[pl.DataFrame, float]:
    """Generate exchangeable multi-hospital data spanning prevalence and practice shifts.

    Clinical state ``C`` observes patient severity + comorbidities cleanly;
    full view ``F`` also uses hospital workflow cues ``W`` that carry prognostic
    signal in the source system (like CinC lab ordering / repeat intensity)
    but are biased and noisily reordered by hospital-specific practice shifts
    ``alpha_h``. Thus ``prevalence_shift_sd`` moves ``e_F`` via O/E drift
    whereas ``practice_shift_sd`` drives genuine ``F``-vs-``C`` rank and error divergence.
    """
    rng = np.random.default_rng(int(spec.seed))

    # Fit canonical source risk distribution for label-free ATC / domain-AUC / MMD anchors.
    n_src = 4000
    s_src = rng.normal(0.0, 1.0, size=n_src)
    w_src = spec.source_practice_informativeness * s_src + rng.normal(0.0, 0.70, size=n_src)
    logit_y_src = -1.25 + 1.05 * s_src + 0.25 * spec.source_practice_informativeness * w_src
    p_true_src = expit(logit_y_src)
    p_f_src = np.clip(
        expit(-1.25 + 0.90 * s_src + 0.35 * spec.practice_weight_in_f * w_src), 1e-4, 1.0 - 1e-4
    )
    y_src = rng.binomial(1, p_true_src)
    source_auroc = float(roc_auc_score(y_src, p_f_src))
    src_conf = np.maximum(p_f_src, 1.0 - p_f_src)
    src_acc = float(np.mean((p_f_src >= 0.5).astype(int) == y_src))
    atc_thresh = float(np.quantile(src_conf, max(0.0, min(1.0, 1.0 - src_acc))))

    # Log-uniform-like skewed hospital sizes matching open surveillance cohorts.
    log_sizes = rng.uniform(
        np.log(spec.min_patients), np.log(spec.max_patients), size=spec.n_hospitals
    )
    hosp_sizes = np.maximum(spec.min_patients, np.round(np.exp(log_sizes)).astype(int))

    rows: list[dict[str, float | str | int]] = []
    for h_idx in range(spec.n_hospitals):
        n_pat = int(hosp_sizes[h_idx])
        case_mix_h = float(rng.normal(0.0, spec.case_mix_sd))
        prev_h = float(rng.normal(0.0, spec.prevalence_shift_sd))
        # Exchangeable mixture: ~50% follow source workflow closely (F helps), ~50% distort practice
        # ordering/intensity (F fails, C robust) — realistic heterogeneity for selective H3.
        regime_mult = 1.4 if rng.random() < 0.5 else 0.15
        eff_prac_sd = regime_mult * spec.practice_shift_sd
        prac_loc_h = float(rng.normal(0.0, 0.50 * eff_prac_sd))
        prac_slope_shift_h = float(rng.normal(0.0, 0.90 * eff_prac_sd))
        prac_extra_noise_h = float(abs(rng.normal(0.0, 0.95 * eff_prac_sd)))

        s_pat = rng.normal(case_mix_h, 1.0, size=n_pat)
        age = np.clip(62.0 + 9.0 * s_pat + rng.normal(0.0, 8.0, size=n_pat), 18.0, 100.0)
        sex_p = float(np.clip(0.53 + 0.04 * case_mix_h, 0.35, 0.70))
        sex = rng.binomial(1, sex_p, size=n_pat).astype(float)
        com = np.clip(0.08 + 0.05 * s_pat + rng.normal(0.0, 0.04, size=n_pat), 0.0, 1.0)

        # True clinical outcome Y depends ONLY on severity, prevalence shift, and true acuity cue;
        # hospital workflow shifts (prac_loc_h, slope shift, noise) perturb W_obs, NOT Y.
        w_true_cue = (
            spec.source_practice_informativeness * s_pat + rng.normal(0.0, 0.70, size=n_pat)
        )
        logit_p_true = (
            -1.25
            + prev_h
            + 1.05 * s_pat
            + 0.25 * spec.source_practice_informativeness * w_true_cue
        )
        y = rng.binomial(1, expit(logit_p_true))

        w_obs = (
            prac_loc_h
            + w_true_cue
            - prac_slope_shift_h * s_pat
            + rng.normal(0.0, prac_extra_noise_h, size=n_pat)
        )
        p_c = np.clip(expit(-1.25 + 1.05 * s_pat), 1e-4, 1.0 - 1e-4)
        p_f = np.clip(
            expit(-1.25 + 0.90 * s_pat + 0.45 * spec.practice_weight_in_f * w_obs),
            1e-4,
            1.0 - 1e-4,
        )
        # Seed disagreement reflects only finite-sample ensemble noise, unrelated to W drift.
        p_f_seed = np.clip(p_f + rng.normal(0.0, 0.015, size=n_pat), 1e-4, 1.0 - 1e-4)
        patient_ids = np.arange(n_pat)

        cpd = clinical_practice_disagreement(p_f, p_c, patient_ids=patient_ids)
        brier_f = float(np.mean((y - p_f) ** 2)) + float(
            abs(rng.normal(0.0, spec.unobs_noise_sd**2))
        )
        brier_c = float(np.mean((y - p_c) ** 2))
        e_f = float(np.sqrt(max(brier_f, 1e-8)))
        e_c = float(np.sqrt(max(brier_c, 1e-8)))
        brier_recal_f, _ = intercept_recalibrated_brier(y, p_f)
        brier_recal_c, _ = intercept_recalibrated_brier(y, p_c)
        e_recal_f = float(np.sqrt(max(brier_recal_f, 1e-8)))
        e_recal_c = float(np.sqrt(max(brier_recal_c, 1e-8)))
        auc_f = float(roc_auc_score(y, p_f)) if np.unique(y).size == 2 else float("nan")
        auc_c = float(roc_auc_score(y, p_c)) if np.unique(y).size == 2 else float("nan")
        oe_f = observed_expected_ratio(y, p_f)

        # Distributional shift proxies reflect mean distribution shift, NOT conditional W|S
        # distortion alone (realistic reason univariate MMD/AUC misses conditional workflow shift).
        domain_auc = float(
            np.clip(0.50 + 0.14 * abs(prac_loc_h) + 0.10 * abs(case_mix_h), 0.50, 0.99)
        )
        mmd = float(max(0.0, 0.025 * (prac_loc_h**2 + case_mix_h**2)))

        rows.append(
            {
                "hospitalid": f"P3H{h_idx:04d}",
                "patient_count": int(n_pat),
                "n_patients": int(n_pat),
                "n_events": int(np.sum(y)),
                "brier_F": brier_f,
                "brier_C": brier_c,
                "brier_recal_F": brier_recal_f,
                "brier_recal_C": brier_recal_c,
                "e_F": e_f,
                "e_C": e_c,
                "e_recal_F": e_recal_f,
                "e_recal_C": e_recal_c,
                "auroc_F": auc_f,
                "auroc_C": auc_c,
                "auroc_drop_F": float(source_auroc - auc_f),
                "auroc_drop_C": float(source_auroc - auc_c),
                "auroc_loss_F": float(1.0 - auc_f),
                "auroc_loss_C": float(1.0 - auc_c),
                "oe_F": float(oe_f),
                "source_auroc": float(source_auroc),
                "case_mix_age": float(np.mean(age)),
                "case_mix_sex_male": float(np.mean(sex)),
                "case_mix_comorbidity_burden": float(np.mean(com)),
                "mean_p": float(patient_weighted_mean(p_f, patient_ids)),
                "mean_p_variance": float(patient_weighted_mean(p_f * (1.0 - p_f), patient_ids)),
                "atc": float(np.mean(np.maximum(p_f, 1.0 - p_f) >= atc_thresh)),
                "doc": float(np.mean(np.abs(2.0 * p_f - 1.0))),
                "cpd_rms": float(cpd.rms),
                "cpd_rank_disagreement": float(cpd.rank_disagreement),
                "cpd_jaccard_top10": float(cpd.jaccard_top10),
                "seed_disagreement": float(np.sqrt(np.mean((p_f - p_f_seed) ** 2))),
                "domain_auc": domain_auc,
                "mmd": mmd,
                "practice_shift_true": float(
                    np.hypot(prac_slope_shift_h, prac_extra_noise_h)
                ),
            }
        )
    return pl.DataFrame(rows), float(hospital_error(y_src, p_f_src, np.arange(n_src)))


def _build_phase3_methods(
    feature_columns: Sequence[str],
    source_error: float,
    ridge_alphas: Sequence[float] | None,
) -> dict[str, object]:
    """Construct all Study 1 methods plus parsimonious 6-feature Phase 3 CPD Ridge."""
    methods = build_forecasters(
        feature_columns,
        source_error=source_error,
        ridge_alpha=1.0,
        ridge_alphas=ridge_alphas,
    )
    lookup = {name: i for i, name in enumerate(feature_columns)}
    p3_cols = [
        lookup[name]
        for name in (
            "cpd_rms",
            "cpd_rank_disagreement",
            "mean_p_variance",
            "mean_p",
            "case_mix_age",
            "case_mix_sex_male",
        )
        if name in lookup
    ]
    if p3_cols:
        if ridge_alphas is not None:
            methods["cpd_phase3_ridge"] = RidgeCVForecaster(
                feature_indices=p3_cols, max_features=8, ridge_alphas=ridge_alphas
            )
        else:
            from preflight.conformal import RidgeForecaster

            methods["cpd_phase3_ridge"] = RidgeForecaster(
                feature_indices=p3_cols, max_features=8, ridge_alpha=1.0
            )
    return methods


def _paired_bootstrap_slack_diff(
    method_frame: pl.DataFrame,
    method_a: str,
    method_b: str,
    resplits: Sequence[Any],
    hospital_table: pl.DataFrame,
    feature_columns: Sequence[str],
    target_col: str,
    normalised: bool,
    ridge_alphas: Sequence[float] | None,
    source_error: float,
    n_boot: int = 100,
    seed: int = 20261220,
) -> dict[str, Any]:
    """Non-circular resplit point difference + hospital-bootstrap 95% CI on mean slack."""
    pivot = method_frame.pivot(on="method", index="resplit", values="mean_slack")
    if method_a not in pivot.columns or method_b not in pivot.columns:
        return {
            "mean_diff": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "significant_win": False,
        }
    diff = (pivot[method_a] - pivot[method_b]).to_numpy().astype(float)
    point_diff = float(np.nanmean(diff))

    ids = hospital_table["hospitalid"].to_list()
    n_hosp = len(ids)
    rng = np.random.default_rng(int(seed) + 77)
    scale_fn = normalised_sample_scale if normalised else None
    boot_splits = resplits[: min(20, len(resplits))]
    methods_map = _build_phase3_methods(
        feature_columns, source_error=source_error, ridge_alphas=ridge_alphas
    )
    boot_methods = {k: methods_map[k] for k in (method_a, method_b) if k in methods_map}
    boot_diffs: list[float] = []
    for _ in range(int(n_boot)):
        sampled_idx = rng.integers(0, n_hosp, size=n_hosp).tolist()
        orig_sampled = [ids[i] for i in sampled_idx]
        new_ids = [f"B{pos}_{hid}" for pos, hid in enumerate(orig_sampled)]
        sub_table = hospital_table[sampled_idx].with_columns(
            pl.Series("hospitalid", new_ids, dtype=pl.String)
        )
        remapped = [
            RoleAssignment(
                roles={
                    new_id: sp.roles[orig_id]
                    for new_id, orig_id in zip(new_ids, orig_sampled, strict=True)
                },
                seed=sp.seed,
            )
            for sp in boot_splits
        ]
        _, b_sum, _ = evaluate_resplits(
            sub_table,
            remapped,
            feature_columns,
            alpha=0.10,
            h3=False,
            methods=boot_methods,
            scope_fit_role="B",
            run_scope=False,
            target_col=target_col,
            normalised_scale_fn=scale_fn,
            ridge_alphas=ridge_alphas,
        )
        b_map = {r["method"]: float(r["mean_slack"]) for r in b_sum.to_dicts()}
        if method_a in b_map and method_b in b_map:
            boot_diffs.append(b_map[method_a] - b_map[method_b])
    arr = np.asarray(boot_diffs, dtype=float)
    if arr.size == 0:
        return {
            "mean_diff": point_diff,
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "significant_win": False,
        }
    ci_lo = float(np.quantile(arr, 0.025))
    ci_hi = float(np.quantile(arr, 0.975))
    return {
        "mean_diff": point_diff,
        "boot_mean_diff": float(arr.mean()),
        "ci_low": ci_lo,
        "ci_high": ci_hi,
        "significant_win": bool(ci_hi < 0.0),
    }


def evaluate_phase3_cohort(
    hospital_table: pl.DataFrame,
    source_error: float,
    target_col: str = "e_recal_F",
    normalised: bool = True,
    ridge_alphas: Sequence[float] | None = DEFAULT_RIDGE_CV_ALPHAS,
    n_resplits: int = 80,
    n_boot: int = 40,
    seed: int = 20261220,
    h3_max_error: float = 0.25,
) -> dict[str, Any]:
    """Run G3 (with mean_p baseline!), H1, H2, H3, and paired bootstrap CI on a cohort."""
    feature_columns = [
        c
        for c in (
            "patient_count",
            "case_mix_age",
            "case_mix_sex_male",
            "case_mix_comorbidity_burden",
            "mean_p",
            "mean_p_variance",
            "atc",
            "doc",
            "cpd_rms",
            "cpd_rank_disagreement",
            "cpd_jaccard_top10",
            "seed_disagreement",
            "domain_auc",
            "mmd",
        )
        if c in hospital_table.columns
    ]
    ids = sorted(hospital_table["hospitalid"].to_list())
    resplits = resplit_confirmatory(
        ids,
        ids,
        seed=seed,
        n_resplits=n_resplits,
        b_fraction=0.35,
        c_fraction=0.40,
        d_fraction=0.25,
    )
    g3_strict = evaluate_g3_cpd_gain(
        hospital_table,
        target_col=target_col,
        cpd_columns=PHASE3_CPD_COLUMNS,
        baseline_columns=PHASE3_BASELINE_WITH_MEAN_P,
        ridge_alphas=ridge_alphas,
    )
    h2 = evaluate_h2(hospital_table, target=target_col)
    scale_fn = normalised_sample_scale if normalised else None
    loss_f = (
        "brier_recal_F"
        if target_col == "e_recal_F"
        else ("auroc_loss_F" if target_col == "auroc_drop_F" else "brier_F")
    )
    loss_c = (
        "brier_recal_C"
        if target_col == "e_recal_F"
        else ("auroc_loss_C" if target_col == "auroc_drop_F" else "brier_C")
    )

    methods_map = _build_phase3_methods(
        feature_columns, source_error=source_error, ridge_alphas=ridge_alphas
    )
    m_frame, m_summary, h3_frame = evaluate_resplits(
        hospital_table,
        resplits,
        feature_columns,
        alpha=0.10,
        h3=True,
        h3_alpha=0.05,
        deployment_max_error=h3_max_error,
        source_error=source_error,
        methods=methods_map,
        scope_fit_role="B",
        target_col=target_col,
        normalised_scale_fn=scale_fn,
        ridge_alphas=ridge_alphas,
        h3_loss_f_col=loss_f,
        h3_loss_c_col=loss_c,
    )
    h1_orig = evaluate_h1(m_summary, alpha=0.10)
    best_non_cpd = str(h1_orig.get("best_baseline", "label_free_ridge"))
    rows_by_method = {row["method"]: row for row in m_summary.to_dicts()}
    p3_row = rows_by_method.get("cpd_phase3_ridge", {})
    best_row = rows_by_method.get(best_non_cpd, {})
    p3_slack = float(p3_row.get("mean_slack", float("nan")))
    best_slack = float(best_row.get("mean_slack", float("nan")))
    p3_cov = float(p3_row.get("coverage", float("nan")))
    paired = _paired_bootstrap_slack_diff(
        m_frame,
        "cpd_phase3_ridge",
        best_non_cpd,
        resplits,
        hospital_table,
        feature_columns,
        target_col=target_col,
        normalised=normalised,
        ridge_alphas=ridge_alphas,
        source_error=source_error,
        n_boot=n_boot,
        seed=seed,
    )
    h1_p3 = {
        "supported": bool(
            p3_cov >= 0.90 - 1e-9 and paired.get("significant_win", False)
        ),
        "cpd_method": "cpd_phase3_ridge",
        "best_baseline": best_non_cpd,
        "cpd_coverage": p3_cov,
        "best_baseline_coverage": float(best_row.get("coverage", float("nan"))),
        "cpd_mean_slack": p3_slack,
        "best_baseline_mean_slack": best_slack,
        "delta_slack_cpd_minus_best": p3_slack - best_slack,
    }
    paired_lfr = (
        paired
        if best_non_cpd == "label_free_ridge"
        else _paired_bootstrap_slack_diff(
            m_frame,
            "cpd_phase3_ridge",
            "label_free_ridge",
            resplits,
            hospital_table,
            feature_columns,
            target_col=target_col,
            normalised=normalised,
            ridge_alphas=ridge_alphas,
            source_error=source_error,
            n_boot=n_boot,
            seed=seed + 1,
        )
    )
    h3_res = evaluate_h3(h3_frame)
    non_cpd_summary = {k: rows_by_method[k] for k in NON_CPD_METHODS if k in rows_by_method}
    worst_decile_c_vs_f = float(
        worst_decile_mean(hospital_table[loss_f].to_numpy().astype(float))
        - worst_decile_mean(hospital_table[loss_c].to_numpy().astype(float))
    )
    return {
        "target_col": target_col,
        "normalised": bool(normalised),
        "n_hospitals": int(hospital_table.height),
        "g3_strict_vs_mean_p": g3_strict,
        "h2": h2,
        "h1_orig_cpd_ridge": h1_orig,
        "h1": h1_p3,
        "h1_paired_vs_best_baseline_ci": paired,
        "h1_paired_vs_label_free_ridge_ci": paired_lfr,
        "h3": h3_res,
        "oracle_always_f_minus_c_worst_decile": worst_decile_c_vs_f,
        "cpd_phase3_ridge_summary": p3_row,
        "cpd_ridge_summary": rows_by_method.get("cpd_ridge", {}),
        "best_baseline_summary": non_cpd_summary.get(best_non_cpd, {}),
        "label_free_ridge_summary": non_cpd_summary.get("label_free_ridge", {}),
        "case_mix_summary": non_cpd_summary.get("case_mix", {}),
    }
