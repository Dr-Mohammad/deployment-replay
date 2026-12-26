"""Certificate evaluation across B/C/D hospital re-splits and H1-H4 analysis."""

from __future__ import annotations

import copy
from collections.abc import Callable, Sequence

import numpy as np
import polars as pl
from scipy.stats import chi2, spearmanr
from scipy.stats import f as f_distribution

from preflight.baselines import NON_CPD_METHODS, build_forecasters
from preflight.conformal import (
    RidgeCVForecaster,
    RidgeForecaster,
    SplitConformalInterval,
    SplitConformalLower,
    SplitConformalUpper,
    SplitConformalUpperNormalised,
)
from preflight.metrics import (
    auroc_flag_failed,
    coverage,
    mean_slack,
    spearman_correlation,
    worst_decile_mean,
)
from preflight.scope import ScopeCheck
from preflight.splits import RoleAssignment

FAILED_AUROC_DROP = 0.05
DEFAULT_DEPLOYMENT_MAX_ERROR = 0.30


def _matrix(table: pl.DataFrame, feature_columns: Sequence[str]) -> np.ndarray:
    if not feature_columns:
        return np.empty((table.height, 0), dtype=float)
    return (
        table.select(
            [
                pl.col(c).cast(pl.Float64, strict=False).fill_null(float("nan"))
                for c in feature_columns
            ]
        )
        .to_numpy()
        .astype(float)
    )


def _subset_by_role(table: pl.DataFrame, assignment: RoleAssignment, role: str) -> pl.DataFrame:
    ids = list(assignment.hospitals_in(role))
    if not ids:
        return table.clear()
    return table.filter(pl.col("hospitalid").is_in(ids)).sort("hospitalid")


def evaluate_resplits(
    hospital_table: pl.DataFrame,
    resplits: Sequence[RoleAssignment],
    feature_columns: Sequence[str],
    alpha: float = 0.10,
    ridge_alpha: float = 1.0,
    failed_auroc_drop: float = FAILED_AUROC_DROP,
    h3: bool = True,
    h3_alpha: float | None = None,
    min_calibration_hospitals_h3: int = 19,
    deployment_max_error: float = DEFAULT_DEPLOYMENT_MAX_ERROR,
    source_auroc: float | None = None,
    source_error: float | None = None,
    methods: dict[str, object] | None = None,
    scope_threshold: float = 0.05,
    scope_fit_role: str = "C",
    run_scope: bool = True,
    target_col: str = "e_F",
    normalised_scale_fn: Callable[[pl.DataFrame], np.ndarray] | None = None,
    ridge_alphas: Sequence[float] | None = None,
    h3_target_f_col: str | None = None,
    h3_target_c_col: str | None = None,
    h3_loss_f_col: str = "brier_F",
    h3_loss_c_col: str = "brier_C",
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Evaluate all methods, scope abstention and H3 across re-splits.

    Returns ``(method_rows, method_summary, h3_rows)``. Each re-split uses
    disjoint B (forecaster), C (calibration) and D (target) hospital sets.
    Optional ``target_col``, ``normalised_scale_fn`` and ``ridge_alphas``
    support Phase 3 normalised / calibration-invariant evaluation while leaving
    frozen Study 1 defaults unchanged.
    """
    if scope_fit_role not in {"B", "C"}:
        raise ValueError(f"scope_fit_role must be 'B' or 'C', got {scope_fit_role!r}")
    resolved_h3_f = h3_target_f_col or target_col
    resolved_h3_c = h3_target_c_col or (
        "e_C" if target_col == "e_F" else target_col.replace("_F", "_C")
    )
    required = {"hospitalid", target_col, "auroc_F"}
    if h3:
        required |= {resolved_h3_f, resolved_h3_c, h3_loss_f_col, h3_loss_c_col}
    missing = sorted(required - set(hospital_table.columns))
    if missing:
        raise ValueError(f"hospital_table missing columns: {missing}")
    if source_auroc is None:
        if "source_auroc" in hospital_table.columns:
            source_auroc = float(hospital_table["source_auroc"][0])
        else:
            source_auroc = float(np.nanmean(hospital_table["auroc_F"].to_numpy()))
    feature_list = list(feature_columns)
    method_rows: list[dict[str, object]] = []
    h3_rows: list[dict[str, object]] = []

    for resplit_index, assignment in enumerate(resplits):
        B = _subset_by_role(hospital_table, assignment, "B")
        C = _subset_by_role(hospital_table, assignment, "C")
        D = _subset_by_role(hospital_table, assignment, "D")
        if B.height == 0 or C.height == 0 or D.height == 0:
            continue
        Z_B = _matrix(B, feature_list)
        Z_C = _matrix(C, feature_list)
        Z_D = _matrix(D, feature_list)
        e_F_B = B[target_col].to_numpy().astype(float)
        e_F_C = C[target_col].to_numpy().astype(float)
        e_F_D = D[target_col].to_numpy().astype(float)
        brier_F_D = (
            D[h3_loss_f_col].to_numpy().astype(float)
            if h3_loss_f_col in D.columns
            else e_F_D**2
        )
        auroc_F_D = D["auroc_F"].to_numpy().astype(float)
        failed = (source_auroc - auroc_F_D) >= failed_auroc_drop
        scale_C = (
            np.asarray(normalised_scale_fn(C), dtype=float).reshape(-1)
            if normalised_scale_fn is not None
            else None
        )
        scale_D = (
            np.asarray(normalised_scale_fn(D), dtype=float).reshape(-1)
            if normalised_scale_fn is not None
            else None
        )

        abstention_rate = float("nan")
        in_scope = np.ones(D.height, dtype=bool)
        Z_scope = Z_B if scope_fit_role == "B" else Z_C
        if run_scope and feature_list and Z_scope.shape[0] >= 3:
            try:
                scope = ScopeCheck(threshold=scope_threshold).fit(Z_scope)
                in_scope = ~scope.abstain(Z_D)
                abstention_rate = float(1.0 - np.mean(in_scope))
            except (ValueError, np.linalg.LinAlgError):
                in_scope = np.ones(D.height, dtype=bool)

        resolved_source_error = (
            float(source_error) if source_error is not None else float(np.mean(e_F_B))
        )
        candidate_methods = (
            dict(methods)
            if methods is not None
            else build_forecasters(
                feature_list,
                source_error=resolved_source_error,
                ridge_alpha=ridge_alpha,
                ridge_alphas=ridge_alphas,
            )
        )
        for method_name, forecaster in candidate_methods.items():
            try:
                if scale_C is not None and scale_D is not None:
                    certificate = SplitConformalUpperNormalised(
                        copy.deepcopy(forecaster), alpha=alpha
                    ).fit(Z_B, e_F_B, Z_C, e_F_C, scale_C)
                    upper = certificate.predict_upper(Z_D, scale_D)
                else:
                    certificate = SplitConformalUpper(
                        copy.deepcopy(forecaster), alpha=alpha
                    ).fit(Z_B, e_F_B, Z_C, e_F_C)
                    upper = certificate.predict_upper(Z_D)
            except (ValueError, RuntimeError, KeyError):
                continue
            row: dict[str, object] = {
                "resplit": resplit_index,
                "method": method_name,
                "alpha": float(alpha),
                "n_fit": int(B.height),
                "n_cal": int(C.height),
                "n_test": int(D.height),
                "n_patients_test": int(D["patient_count"].sum())
                if "patient_count" in D.columns
                else 0,
                "q": float(certificate.q_),
                "coverage": coverage(e_F_D, upper),
                "mean_slack": mean_slack(e_F_D, upper),
                "spearman_u_e": spearman_correlation(upper, e_F_D),
                "flagging_auroc": auroc_flag_failed(upper, failed),
                "worst_decile_brier": worst_decile_mean(brier_F_D),
                "abstention_rate": abstention_rate,
                "coverage_in_scope": float(np.mean(e_F_D[in_scope] <= upper[in_scope]))
                if np.any(in_scope)
                else float("nan"),
            }
            method_rows.append(row)

        if h3:
            alpha_h3 = float(h3_alpha) if h3_alpha is not None else float(alpha) / 2.0
            forecaster_key = "cpd_ridge" if "cpd_ridge" in candidate_methods else None
            if C.height >= min_calibration_hospitals_h3 and forecaster_key is not None:
                forecaster_f = copy.deepcopy(candidate_methods[forecaster_key])
                forecaster_c = copy.deepcopy(candidate_methods[forecaster_key])
                f_B = B[resolved_h3_f].to_numpy().astype(float)
                f_C = C[resolved_h3_f].to_numpy().astype(float)
                c_B = B[resolved_h3_c].to_numpy().astype(float)
                c_C = C[resolved_h3_c].to_numpy().astype(float)
                if scale_C is not None and scale_D is not None:
                    cert_f = SplitConformalUpperNormalised(forecaster_f, alpha=alpha_h3).fit(
                        Z_B, f_B, Z_C, f_C, scale_C
                    )
                    cert_c = SplitConformalUpperNormalised(forecaster_c, alpha=alpha_h3).fit(
                        Z_B, c_B, Z_C, c_C, scale_C
                    )
                    u_f = cert_f.predict_upper(Z_D, scale_D)
                    u_c = cert_c.predict_upper(Z_D, scale_D)
                else:
                    cert_f = SplitConformalUpper(forecaster_f, alpha=alpha_h3).fit(
                        Z_B, f_B, Z_C, f_C
                    )
                    cert_c = SplitConformalUpper(forecaster_c, alpha=alpha_h3).fit(
                        Z_B, c_B, Z_C, c_C
                    )
                    u_f = cert_f.predict_upper(Z_D)
                    u_c = cert_c.predict_upper(Z_D)
                choose_f = u_f <= u_c
                loss_f = D[h3_loss_f_col].to_numpy().astype(float)
                loss_c = D[h3_loss_c_col].to_numpy().astype(float)
                selected_brier = np.where(choose_f, loss_f, loss_c)
                collect_labels = (u_f > deployment_max_error) & (u_c > deployment_max_error)
                h3_rows.append(
                    {
                        "resplit": resplit_index,
                        "n_test": int(D.height),
                        "n_patients_test": int(D["patient_count"].sum())
                        if "patient_count" in D.columns
                        else 0,
                        "selection_worst_decile_brier": worst_decile_mean(selected_brier),
                        "always_f_worst_decile_brier": worst_decile_mean(loss_f),
                        "always_c_worst_decile_brier": worst_decile_mean(loss_c),
                        "fraction_choose_f": float(np.mean(choose_f)),
                        "fraction_collect_local_labels": float(np.mean(collect_labels)),
                    }
                )

    if method_rows:
        method_frame = pl.DataFrame(method_rows)
        method_summary = (
            method_frame.group_by("method")
            .agg(
                pl.len().alias("n_resplits"),
                pl.col("coverage").mean().alias("coverage"),
                pl.col("coverage").std().alias("coverage_sd"),
                pl.col("mean_slack").mean().alias("mean_slack"),
                pl.col("mean_slack").std().alias("mean_slack_sd"),
                pl.col("spearman_u_e").mean().alias("spearman_u_e"),
                pl.col("flagging_auroc").mean().alias("flagging_auroc"),
                pl.col("worst_decile_brier").mean().alias("worst_decile_brier"),
                pl.col("q").mean().alias("mean_q"),
                pl.col("abstention_rate").mean().alias("abstention_rate"),
                pl.col("coverage_in_scope").mean().alias("coverage_in_scope"),
            )
            .sort("method")
        )
    else:
        method_frame = pl.DataFrame()
        method_summary = pl.DataFrame()
    h3_frame = pl.DataFrame(h3_rows) if h3_rows else pl.DataFrame()
    return method_frame, method_summary, h3_frame


def evaluate_secondary_targets(
    hospital_table: pl.DataFrame,
    resplits: Sequence[RoleAssignment],
    feature_columns: Sequence[str],
    alpha: float = 0.10,
    ridge_alpha: float = 1.0,
    forecaster_name: str = "cpd_ridge",
) -> pl.DataFrame:
    """Evaluate lower bound on AUROC and two-sided interval on O/E ratio.

    Both use the same split-conformal recipe and forecaster family as the
    primary upper certificate. The O/E target is expected to be the hardest to
    forecast without labels.
    """
    required = {"hospitalid", "auroc_F", "oe_F"}
    missing = sorted(required - set(hospital_table.columns))
    if missing:
        raise ValueError(f"hospital_table missing columns: {missing}")
    feature_list = list(feature_columns)
    rows: list[dict[str, object]] = []
    for resplit_index, assignment in enumerate(resplits):
        B = _subset_by_role(hospital_table, assignment, "B")
        C = _subset_by_role(hospital_table, assignment, "C")
        D = _subset_by_role(hospital_table, assignment, "D")
        if B.height == 0 or C.height == 0 or D.height == 0:
            continue
        Z_B = _matrix(B, feature_list)
        Z_C = _matrix(C, feature_list)
        Z_D = _matrix(D, feature_list)
        methods = build_forecasters(
            feature_list,
            source_error=float(B["e_F"].mean()),
            ridge_alpha=ridge_alpha,
        )
        forecaster = methods.get(forecaster_name)
        if forecaster is None:
            continue
        auroc_B = B["auroc_F"].to_numpy().astype(float)
        auroc_C = C["auroc_F"].to_numpy().astype(float)
        auroc_D = D["auroc_F"].to_numpy().astype(float)
        oe_B = B["oe_F"].to_numpy().astype(float)
        oe_C = C["oe_F"].to_numpy().astype(float)
        oe_D = D["oe_F"].to_numpy().astype(float)
        finite_b = np.isfinite(oe_B)
        finite_c = np.isfinite(oe_C)
        try:
            lower_cert = SplitConformalLower(copy.deepcopy(forecaster), alpha=alpha).fit(
                Z_B, auroc_B, Z_C, auroc_C
            )
            auroc_lower = lower_cert.predict_lower(Z_D)
            auroc_cov = float(np.mean(auroc_D >= auroc_lower))
        except (ValueError, RuntimeError):
            auroc_cov = float("nan")
        oe_cov = float("nan")
        if np.sum(finite_b) >= 3 and np.sum(finite_c) >= 3:
            try:
                interval = SplitConformalInterval(copy.deepcopy(forecaster), alpha=alpha).fit(
                    Z_B[finite_b], oe_B[finite_b], Z_C[finite_c], oe_C[finite_c]
                )
                lower, upper = interval.predict_interval(Z_D)
                oe_cov = float(np.mean((oe_D >= lower) & (oe_D <= upper)))
            except (ValueError, RuntimeError):
                oe_cov = float("nan")
        rows.append(
            {
                "resplit": resplit_index,
                "auroc_lower_coverage": auroc_cov,
                "oe_interval_coverage": oe_cov,
            }
        )
    return pl.DataFrame(rows) if rows else pl.DataFrame()


def evaluate_h1(method_summary: pl.DataFrame, alpha: float = 0.10) -> dict[str, object]:
    """H1: CPD ridge lowers mean slack vs the best non-CPD label-free baseline."""
    if method_summary.is_empty():
        return {"supported": False, "reason": "no method results"}
    rows = {row["method"]: row for row in method_summary.iter_rows(named=True)}
    if "cpd_ridge" not in rows:
        return {"supported": False, "reason": "cpd_ridge missing"}
    cpd = rows["cpd_ridge"]
    baseline_names = [name for name in NON_CPD_METHODS if name in rows]
    if not baseline_names:
        return {"supported": False, "reason": "no non-CPD baselines"}
    best_name = min(baseline_names, key=lambda name: float(rows[name]["mean_slack"]))
    best = rows[best_name]
    slack_cpd = float(cpd["mean_slack"])
    slack_best = float(best["mean_slack"])
    coverage_cpd = float(cpd["coverage"])
    supported = bool(coverage_cpd >= (1.0 - float(alpha)) - 1e-9 and slack_cpd < slack_best)
    return {
        "supported": supported,
        "cpd_method": "cpd_ridge",
        "best_baseline": best_name,
        "cpd_coverage": coverage_cpd,
        "best_baseline_coverage": float(best["coverage"]),
        "cpd_mean_slack": slack_cpd,
        "best_baseline_mean_slack": slack_best,
        "delta_slack_cpd_minus_best": slack_cpd - slack_best,
        "coverage_target": 1.0 - float(alpha),
    }


def _ols_rss(X: np.ndarray, y: np.ndarray) -> tuple[float, float, int]:
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    residuals = y - X @ beta
    rss = float(np.sum(residuals**2))
    tss = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - rss / tss if tss > 0 else float("nan")
    return rss, r2, int(np.linalg.matrix_rank(X))


def evaluate_h2(
    hospital_table: pl.DataFrame,
    target: str = "e_F",
    self_confidence_column: str = "mean_p_variance",
    case_mix_columns: Sequence[str] = (
        "case_mix_age",
        "case_mix_sex_male",
        "case_mix_comorbidity_burden",
    ),
    cpd_columns: Sequence[str] = (
        "cpd_rms",
        "cpd_rank_disagreement",
        "cpd_jaccard_top10",
    ),
) -> dict[str, object]:
    """H2: CPD explains between-hospital error variation beyond self-confidence/case mix."""
    case_mix = [c for c in case_mix_columns if c in hospital_table.columns]
    cpd = [c for c in cpd_columns if c in hospital_table.columns]
    needed = [target, self_confidence_column, *case_mix, *cpd]
    missing = [c for c in needed if c not in hospital_table.columns]
    if missing:
        return {"supported": False, "reason": f"missing columns: {missing}"}
    if not cpd:
        return {"supported": False, "reason": "no CPD columns"}
    data = hospital_table.select(
        [pl.col(c).cast(pl.Float64, strict=False).fill_null(float("nan")) for c in needed]
    )
    values = data.to_numpy().astype(float)
    finite = np.all(np.isfinite(values), axis=1)
    values = values[finite]
    if values.shape[0] <= len(needed) + 2:
        return {"supported": False, "reason": "too few complete hospitals"}
    y = values[:, 0]
    n_reduced = 2 + len(case_mix)
    reduced = np.column_stack([np.ones(values.shape[0]), values[:, 1:n_reduced]])
    full = np.column_stack([reduced, values[:, n_reduced:]])
    rss_r, r2_r, rank_r = _ols_rss(reduced, y)
    rss_f, r2_f, rank_f = _ols_rss(full, y)
    df1 = max(rank_f - rank_r, 1)
    df2 = max(values.shape[0] - rank_f, 1)
    if rss_f <= 0:
        f_stat = float("inf")
        p_value = 0.0
    else:
        f_stat = float(((rss_r - rss_f) / df1) / (rss_f / df2))
        p_value = float(f_distribution.sf(f_stat, df1, df2))
    delta_r2 = float(r2_f - r2_r)
    return {
        "supported": bool(delta_r2 > 0.0 and p_value < 0.05),
        "n_hospitals": int(values.shape[0]),
        "r2_reduced": float(r2_r),
        "r2_full": float(r2_f),
        "delta_r2": delta_r2,
        "f_stat": f_stat,
        "p_value": p_value,
        "df1": int(df1),
        "df2": int(df2),
    }


def evaluate_h3(h3_rows: pl.DataFrame) -> dict[str, object]:
    """H3: certificate-guided F/C selection vs always-F and always-C."""
    if h3_rows.is_empty():
        return {"supported": False, "reason": "no H3 rows"}
    selection = float(h3_rows["selection_worst_decile_brier"].mean())
    always_f = float(h3_rows["always_f_worst_decile_brier"].mean())
    always_c = float(h3_rows["always_c_worst_decile_brier"].mean())
    best_fixed = min(always_f, always_c)
    return {
        "supported": bool(selection < best_fixed),
        "n_resplits": int(h3_rows.height),
        "selection_worst_decile_brier": selection,
        "always_f_worst_decile_brier": always_f,
        "always_c_worst_decile_brier": always_c,
        "delta_vs_best_fixed": selection - best_fixed,
        "fraction_choose_f": float(h3_rows["fraction_choose_f"].mean()),
        "fraction_collect_local_labels": float(h3_rows["fraction_collect_local_labels"].mean()),
    }


def evaluate_h4(
    hospital_table: pl.DataFrame,
    strength_column: str = "practice_shift",
    cpd_column: str = "cpd_rms",
    error_column: str = "e_F",
) -> dict[str, object]:
    """H4: CPD rises with injected practice shift and tracks error increase."""
    needed = [strength_column, cpd_column, error_column]
    missing = [c for c in needed if c not in hospital_table.columns]
    if missing:
        return {"supported": False, "reason": f"missing columns: {missing}"}
    values = hospital_table.select(
        [pl.col(c).cast(pl.Float64, strict=False).fill_null(float("nan")) for c in needed]
    ).to_numpy().astype(float)
    values = values[np.all(np.isfinite(values), axis=1)]
    if values.shape[0] < 4:
        return {"supported": False, "reason": "too few complete hospitals"}
    strength, cpd, error = values[:, 0], values[:, 1], values[:, 2]

    def _corr(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
        if np.all(x == x[0]) or np.all(y == y[0]):
            return float("nan"), float("nan")
        result = spearmanr(x, y)
        return float(result.statistic), float(result.pvalue)

    rho_shift_cpd, p_shift_cpd = _corr(strength, cpd)
    rho_shift_error, p_shift_error = _corr(strength, error)
    rho_cpd_error, p_cpd_error = _corr(cpd, error)
    supported = bool(
        np.isfinite(rho_shift_cpd)
        and np.isfinite(rho_shift_error)
        and rho_shift_cpd > 0.0
        and rho_shift_error > 0.0
        and p_shift_cpd < 0.05
    )
    return {
        "supported": supported,
        "n_hospitals": int(values.shape[0]),
        "spearman_shift_cpd": rho_shift_cpd,
        "p_shift_cpd": p_shift_cpd,
        "spearman_shift_error": rho_shift_error,
        "p_shift_error": p_shift_error,
        "spearman_cpd_error": rho_cpd_error,
        "p_cpd_error": p_cpd_error,
    }


def evaluate_g2_heterogeneity(
    hospital_table: pl.DataFrame,
    metric_col: str = "oe_F",
    events_col: str = "n_events",
    patients_col: str = "patient_count",
) -> dict[str, object]:
    """G2: between-hospital heterogeneity above binomial sampling noise.

    DerSimonian-Laird random-effects moment estimator on hospital log observed/
    expected ratios with inverse-variance weights ``events_i``. A clear tau and
    I^2 above zero means there is a hospital-level quantity worth forecasting.
    """
    needed = [metric_col, events_col, patients_col]
    missing = [c for c in needed if c not in hospital_table.columns]
    if missing:
        return {"passed": False, "reason": f"missing columns: {missing}"}
    values = hospital_table.select(
        [pl.col(c).cast(pl.Float64, strict=False).fill_null(float("nan")) for c in needed]
    ).to_numpy().astype(float)
    values = values[np.all(np.isfinite(values), axis=1)]
    metric, events = values[:, 0], values[:, 1]
    keep = (metric > 0.0) & (events > 0.0)
    y = np.log(metric[keep])
    events = events[keep]
    k = int(y.size)
    if k < 5:
        return {"passed": False, "reason": "too few hospitals with positive events"}
    weights = events.astype(float)
    mean = float(np.sum(weights * y) / np.sum(weights))
    q = float(np.sum(weights * (y - mean) ** 2))
    c = float(np.sum(weights) - np.sum(weights**2) / np.sum(weights))
    tau2 = max(0.0, (q - (k - 1)) / c) if c > 0 else 0.0
    i2 = max(0.0, (q - (k - 1)) / q) if q > 0 else 0.0
    p_value = float(chi2.sf(q, k - 1)) if k > 1 else float("nan")
    passed = bool(tau2 > 0.0 and p_value < 0.05 and i2 > 0.25)
    return {
        "passed": passed,
        "n_hospitals": k,
        "mean_oe": float(np.mean(metric[keep])),
        "tau": float(np.sqrt(tau2)),
        "tau2": float(tau2),
        "i2": float(i2),
        "q_statistic": q,
        "p_value": p_value,
    }


def evaluate_g3_cpd_gain(
    hospital_table: pl.DataFrame,
    target_col: str = "e_F",
    cpd_columns: Sequence[str] = (
        "cpd_rms",
        "cpd_rank_disagreement",
        "cpd_jaccard_top10",
    ),
    baseline_columns: Sequence[str] = (
        "mean_p_variance",
        "case_mix_age",
        "case_mix_sex_male",
    ),
    ridge_alpha: float = 1.0,
    ridge_alphas: Sequence[float] | None = None,
) -> dict[str, object]:
    """G3: leave-one-hospital-out forecast gain of CPD over self-confidence/case mix."""
    cpd = [c for c in cpd_columns if c in hospital_table.columns]
    baseline = [c for c in baseline_columns if c in hospital_table.columns]
    if not cpd or not baseline:
        return {"passed": False, "reason": "CPD or baseline columns missing"}
    # Baseline columns must come before CPD so reduced_Z isolates the baseline view.
    needed = [target_col, *baseline, *cpd]
    values = hospital_table.select(
        [pl.col(c).cast(pl.Float64, strict=False).fill_null(float("nan")) for c in needed]
    ).to_numpy().astype(float)
    values = values[np.all(np.isfinite(values), axis=1)]
    n, _n_cols = values.shape
    if n < 12:
        return {"passed": False, "reason": "too few development hospitals"}
    target = values[:, 0]
    base_end = 1 + len(baseline)
    full_Z = values[:, 1 : base_end + len(cpd)]
    reduced_Z = values[:, 1:base_end]
    errors_full: list[float] = []
    errors_reduced: list[float] = []
    for i in range(n):
        train_idx = np.arange(n) != i
        for Z, errors in ((full_Z, errors_full), (reduced_Z, errors_reduced)):
            if ridge_alphas is not None:
                model: RidgeForecaster | RidgeCVForecaster = RidgeCVForecaster(
                    feature_indices=list(range(Z.shape[1])),
                    max_features=8,
                    ridge_alphas=ridge_alphas,
                ).fit(Z[train_idx], target[train_idx])
            else:
                model = RidgeForecaster(
                    feature_indices=list(range(Z.shape[1])),
                    max_features=8,
                    ridge_alpha=ridge_alpha,
                ).fit(Z[train_idx], target[train_idx])
            errors.append(float(model.predict(Z[i : i + 1])[0] - target[i]) ** 2)
    mse_full = float(np.mean(errors_full))
    mse_reduced = float(np.mean(errors_reduced))
    relative_reduction = (
        float((mse_reduced - mse_full) / mse_reduced) if mse_reduced > 0 else float("nan")
    )
    passed = bool(np.isfinite(relative_reduction) and relative_reduction >= 0.10)
    return {
        "passed": passed,
        "n_development_hospitals": n,
        "mse_full": mse_full,
        "mse_reduced": mse_reduced,
        "relative_reduction": relative_reduction,
        "threshold": 0.10,
    }

