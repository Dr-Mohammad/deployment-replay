#!/usr/bin/env python3
"""Figures for the two-study Phase 3 manuscript (600 dpi TIFF, BDMA format).

Reads only exports: paper/numbers.json, results/phase3/study2_dev_gates.json,
results/phase3/study2_confirmatory.json (hospital-level rows) and the Study 1 bootstrap
sample size in results/posthoc/full_results_table.json. No raw data.
Before drawing the per-hospital figure, the hospital rows are checked to
reproduce the registered H1/H2 slack values; the check is written to
results/phase3/study2_figure_check.json.

Run: .venv/Scripts/python.exe scripts/make_figures.py
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from preflight import study2  # noqa: E402
from preflight.baselines import ConstantForecaster  # noqa: E402
from preflight.conformal import SplitConformalUpper, SplitConformalUpperNormalised  # noqa: E402
from preflight.figures import BLUE, GREY, ORANGE, _save, _style, concept_figure  # noqa: E402
from preflight.phase3 import normalised_sample_scale  # noqa: E402
from preflight.splits import resplit_confirmatory  # noqa: E402

OUT = Path("paper/figures")
CHECK = Path("results/phase3/study2_figure_check.json")
SEED = 20261215
WIDTH = 17 / 2.54  # inches: drawn at final printed size, so font sizes are real
INK, LIGHT = "#1F2937", "#A3ABB8"
PRINT_STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "sans",
    "mathtext.it": "sans:italic",
    "font.size": 8,
    "axes.labelsize": 8.5,
    "axes.titlesize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.linewidth": 0.7,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "figure.constrained_layout.use": True,
}


def _load(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def hospital_table(s2: dict) -> pl.DataFrame:
    return pl.DataFrame(s2["hospital_rows"]).rename({"n_patients": "patient_count"})


def reproduce(table: pl.DataFrame, s2: dict) -> dict:
    """Recompute the registered slack means from the exported hospital rows."""
    ids = sorted(table["hospitalid"].to_list())
    resplits = resplit_confirmatory(ids, ids, seed=SEED, n_resplits=s2["n_resplits"])
    frame = study2.certificate_frame(table, resplits, s2["source_error"])
    out = {"registered": s2["mean_slack"], "recomputed": {}}
    for method in s2["mean_slack"]:
        out["recomputed"][method] = float(frame[f"mean_slack_{method}"].mean())
    out["max_abs_diff"] = max(
        abs(out["recomputed"][m] - out["registered"][m]) for m in s2["mean_slack"]
    )
    out["reproduced"] = out["max_abs_diff"] < 1e-9
    return out


def effects_figure(numbers: dict, dev: dict, s2: dict, n_study1: int) -> None:
    """Paired slack differences with 95% CIs across the three tests, on one shared scale."""
    boot = numbers["bootstrap"]
    keys = ("mean", "ci_low", "ci_high")
    labels = [
        f"Study 1\n({n_study1:,} hospitals)",
        f"Study 2 development\n({dev['n_development_hospitals']:,} hospitals)",
        f"Study 2 confirmatory\n({s2['n_confirmatory_hospitals']:,} hospitals)",
    ]
    panels = {
        "Case mix minus unconditional bound": [
            [boot[f"paired.case_mix_minus_unconditional.{k}"] for k in keys],
            [dev["h1_case_mix_minus_unconditional"][k] for k in keys],
            [s2["h1"][k] for k in keys],
        ],
        "Case mix plus CPD minus case mix": [
            [boot[f"paired.cpd_minus_case_mix.cpd_ridge.{k}"] for k in keys],
            [dev["h2_cpd_minus_case_mix"][k] for k in keys],
            [s2["h2"][k] for k in keys],
        ],
    }
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 6.6 / 2.54), sharex=True, sharey=True)
    for ax, (title, values) in zip(axes, panels.items(), strict=True):
        for y, (mean, low, high) in enumerate(values):
            ax.plot([low, high], [y, y], color=BLUE, lw=1.8, solid_capstyle="butt")
            ax.plot(mean, y, "o", color=BLUE, ms=5.5)
            text = f"{mean:.4f} ({low:.4f} to {high:.4f})".replace("-", "\u2212")
            ax.text((low + high) / 2, y - 0.2, text, ha="center", va="bottom", fontsize=7.5,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 1})
        ax.axvline(0, color=GREY, lw=1, ls=(0, (5, 3)), zorder=0)
        ax.set_title(title)
        ax.set_xlabel("Difference in mean slack (95% CI)")
        ax.set_xticks([-0.06, -0.04, -0.02, 0, 0.02])
        _style(ax)
        ax.grid(False, axis="y")
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(range(3), labels)
    axes[0].set_ylim(2.45, -0.6)
    axes[0].set_xlim(-0.075, 0.035)
    _save(fig, OUT / "fig2_hypothesis_effects.tiff", fixed_size=True)


def certificate_figure(table: pl.DataFrame, s2: dict) -> dict:
    """One re-split: certificate against observed error on evaluation hospitals."""
    ids = sorted(table["hospitalid"].to_list())
    roles = resplit_confirmatory(ids, ids, seed=SEED, n_resplits=1)[0].roles
    part = {r: table.filter(pl.col("hospitalid").is_in([h for h in ids if roles[h] == r]))
            for r in ("B", "C", "D")}
    feats = list(study2.FEATURES)

    def z(frame: pl.DataFrame) -> np.ndarray:
        return frame.select(feats).to_numpy().astype(float)

    e = {r: part[r]["e_F"].to_numpy() for r in part}
    unc = SplitConformalUpper(ConstantForecaster(s2["source_error"])).fit(
        z(part["B"]), e["B"], z(part["C"]), e["C"])
    cm = SplitConformalUpperNormalised(copy.deepcopy(study2.ridge([0, 1, 2]))).fit(
        z(part["B"]), e["B"], z(part["C"]), e["C"], normalised_sample_scale(part["C"]))
    uppers = {
        "Unconditional bound": unc.predict_upper(z(part["D"])),
        "Case-mix certificate": cm.predict_upper(z(part["D"]), normalised_sample_scale(part["D"])),
    }
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 8.8 / 2.54), sharex=True, sharey=True)
    summary = {}
    limits = (0.25, 0.65)
    for ax, (name, upper) in zip(axes, uppers.items(), strict=True):
        covered = e["D"] <= upper
        assert min(e["D"].min(), upper.min()) > limits[0]
        assert max(e["D"].max(), upper.max()) < limits[1]
        ax.plot(limits, limits, color=GREY, lw=1, ls=(0, (5, 3)), zorder=1)
        ax.scatter(e["D"][covered], upper[covered], s=13, color=BLUE, alpha=0.55, lw=0,
                   label="Error within the bound")
        ax.scatter(e["D"][~covered], upper[~covered], s=17, marker="^", color=ORANGE, lw=0,
                   label="Error above the bound")
        ax.text(0.588, 0.608, "$U = e_F$", rotation=45, rotation_mode="anchor", ha="center",
                color=INK, fontsize=8)
        summary[name] = {"coverage": float(covered.mean()),
                         "mean_slack": float(np.mean(upper - e["D"]))}
        ax.set_title(f"{name}\ncoverage {covered.mean():.3f}, "
                     f"mean slack {np.mean(upper - e['D']):.4f}")
        ax.set_xlabel("Observed hospital error $e_F$")
        ax.set(xlim=limits, ylim=limits, aspect="equal")
        ax.set_xticks([0.3, 0.4, 0.5, 0.6])
        ax.set_yticks([0.3, 0.4, 0.5, 0.6])
        _style(ax)
    axes[0].set_ylabel("Certificate $U$")
    axes[0].legend(frameon=False, loc="lower right", handletextpad=0.2, borderaxespad=0.1)
    _save(fig, OUT / "fig3_certificate_vs_error.tiff", fixed_size=True)
    return {"n_evaluation_hospitals": int(part["D"].height), **summary}


def drivers_figure(table: pl.DataFrame) -> dict:
    e = table["e_F"].to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 7.6 / 2.54), sharey=True)
    out = {}
    for ax, col, label in zip(axes, ("mean_p", "cpd_rms"),
                              ("Mean predicted risk", "Clinical\u2013practice disagreement (CPD)"),
                              strict=True):
        x = table[col].to_numpy()
        rho = float(spearmanr(x, e).statistic)
        out[col] = rho
        ax.scatter(x, e, s=9, alpha=0.35, color=BLUE, lw=0)
        ax.set_xlabel(label)
        ax.set_title(f"Spearman {rho:.2f}")
        _style(ax)
    axes[0].set_ylabel("Observed hospital error $e_F$")
    _save(fig, OUT / "fig5_error_drivers.tiff", fixed_size=True)
    return out


def shift_figure(dev: dict, s2: dict) -> None:
    names = ("CPD", "Mean predicted\nrisk", "Self-confidence", "Hospital\nerror $e_F$")
    d = dev["gate_b"]["contrast_spearman_strength_delta"]
    dev_vals = [d["cpd_rms"], d["mean_p"], d["self_confidence"], d["e_F"]]
    h3 = s2["h3"]
    conf_vals = [h3["spearman_strength_delta_cpd"], h3["spearman_strength_delta_mean_p"],
                 h3["spearman_strength_delta_self_confidence"], h3["spearman_strength_delta_e_F"]]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(12 / 2.54, 7.4 / 2.54))
    for offset, values, color, label in (
        (-0.17, dev_vals, LIGHT, "Development (2022–2023)"),
        (0.17, conf_vals, BLUE, "Confirmatory (2021)"),
    ):
        bars = ax.bar(x + offset, values, 0.31, color=color, label=label)
        ax.bar_label(bars, fmt="%.2f", padding=2, fontsize=7.5)
    ax.set_xticks(x, names)
    ax.tick_params(axis="x", length=0)
    ax.set_ylabel("Spearman correlation with shift strength")
    ax.set_yticks(np.arange(0, 1.01, 0.2))
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, loc="upper right", ncols=2, columnspacing=1.2, handlelength=1.2)
    _style(ax)
    ax.grid(False, axis="x")
    _save(fig, OUT / "fig4_shift_specificity.tiff", fixed_size=True)


def main() -> int:
    plt.rcParams.update(PRINT_STYLE)
    numbers = _load("paper/numbers.json")
    dev = _load("results/phase3/study2_dev_gates.json")
    s2 = _load("results/phase3/study2_confirmatory.json")
    table = hospital_table(s2)
    check = reproduce(table, s2)
    if not check["reproduced"]:
        raise RuntimeError(f"hospital rows do not reproduce registered slack: {check}")
    OUT.mkdir(parents=True, exist_ok=True)
    concept_figure(OUT)
    n_study1 = _load("results/posthoc/full_results_table.json")["metadata"]["n_hospitals"]
    effects_figure(numbers, dev, s2, n_study1)
    check["figure3_one_resplit"] = certificate_figure(table, s2)
    check["figure5_spearman_with_e_F"] = drivers_figure(table)
    shift_figure(dev, s2)
    check["status"] = "POST_HOC_DESCRIPTIVE_FIGURE_CHECK"
    CHECK.write_text(json.dumps(check, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(check, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
