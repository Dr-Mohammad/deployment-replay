#!/usr/bin/env python3
"""Figures of the replay paper, from the aggregate files in ``results/replay/`` only.

Each figure is written twice to ``paper/jbi_v2/figures/``: a vector PDF for LaTeX and a
600-dpi TIFF for upload. ``graphical_abstract`` is written as TIFF and PNG.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Patch, Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from preflight.figures import BLUE, GREY, ORANGE, _save, _style  # noqa: E402
from scripts.make_figures import INK, LIGHT, PRINT_STYLE  # noqa: E402
from scripts.make_replay_numbers import LOOKS, METHODS, REGIONS, SCENARIOS, load  # noqa: E402

OUT = ROOT / "paper" / "jbi_v2" / "figures"
CM = 1 / 2.54
GREEN = "#1B9E77"  # blue, orange and green pass the colour-vision check on white, all pairs
NOMINAL, CRITERION = 0.90, 0.88
SERIES = {"replay": (BLUE, "o", "-", "Replay"),
          "random_effects": (ORANGE, "s", "--", "Random effects"),
          "whole_constant": (GREEN, "^", ":", "Whole hospitals, constant")}


def save(fig: plt.Figure, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf", metadata={"CreationDate": None})
    _save(fig, OUT / f"{name}.tiff", fixed_size=True)


def _arrow(ax: plt.Axes, start: tuple, end: tuple) -> None:
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=9, color="#4B5563",
                                 linewidth=1.0, shrinkA=0, shrinkB=0))


def _patients(ax: plt.Axes, x: float, y: float, target: str, w: float = 6.6) -> None:
    """One hospital's admissions at a look: labelled, seen without outcome, target."""
    parts = ((0.22, BLUE, 0.85), (0.16, BLUE, 0.28), (0.30, ORANGE, 0.75), (0.32, LIGHT, 0.35))
    left = x
    for share, colour, alpha in parts:
        ax.add_patch(Rectangle((left, y), share * w - 0.05, 0.42, facecolor=colour, alpha=alpha,
                               edgecolor="none"))
        left += share * w
    ax.text(x + 0.53 * w, y + 0.2, target, fontsize=7.5, color=INK, ha="center", va="center")


def concept(name: str = "Fig1", height: float = 9.0) -> plt.Figure:
    width = 17.0
    fig = plt.figure(figsize=(width * CM, height * CM), layout="none")
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, width), ylim=(0, 9.0))
    ax.axis("off")
    ax.add_patch(Rectangle((0.2, 3.05), 16.6, 5.75, facecolor=BLUE, alpha=0.06, edgecolor="none"))
    ax.add_patch(Rectangle((0.2, 0.95), 16.6, 1.9, facecolor=ORANGE, alpha=0.08,
                           edgecolor="none"))
    ax.text(0.45, 8.4, "Hospitals with outcomes, each replayed as if it were new", fontsize=8.5,
            fontweight="bold", color=INK, va="center")
    ax.text(0.45, 2.5, "New hospital at the same look", fontsize=8.5, fontweight="bold",
            color=INK, va="center")
    for i, label in enumerate(("Hospital 1", "Hospital 2", "Hospital 3", "Hospital $n$")):
        y = 7.35 - 0.78 * i - (0.35 if i == 3 else 0)
        ax.text(0.45, y + 0.21, label, fontsize=8, color=INK, va="center")
        _patients(ax, 2.35, y, f"$T_{{{i + 1 if i < 3 else 'n'}}}$ known")
    ax.text(5.6, 5.42, "···", fontsize=11, color=INK, ha="center", va="center")
    ax.annotate("", (8.9, 4.1), (2.35, 4.1),
                arrowprops={"arrowstyle": "-|>", "color": "#4B5563", "linewidth": 0.8})
    ax.text(5.6, 3.72, "admissions in order", fontsize=7.5, color=INK, ha="center", va="center")
    ax.text(0.45, 1.66, "Hospital $n{+}1$", fontsize=8, color=INK, va="center")
    _patients(ax, 2.35, 1.45, "$T$ unknown")

    def box(x: float, y: float, w: float, h: float, head: str, body: str, colour: str) -> None:
        ax.add_patch(Rectangle((x, y), w, h, facecolor="white", edgecolor=colour, linewidth=1.1))
        ax.text(x + w / 2, y + h - 0.36, head, fontsize=8, fontweight="bold", color=INK,
                ha="center", va="center")
        ax.text(x + w / 2, y + (h - 0.55) / 2, body, fontsize=7.6, color=INK, ha="center",
                va="center", linespacing=1.4)

    box(9.6, 6.1, 3.1, 1.95, "Score", "$S_i=(T_i-g_i)/\\sigma_i$\nforecast $g$, scale $\\sigma$\n"
        "from set B", BLUE)
    box(13.4, 6.1, 3.1, 1.95, "Quantile", "$q$ = conformal\nquantile of the\nscores in set C",
        BLUE)
    box(11.2, 3.35, 5.3, 1.75, "Several looks (path)", "take the largest score of each\n"
        "hospital over the looks, then one $q^{*}$", BLUE)
    box(11.2, 1.15, 5.3, 1.5, "Certificate", "$T\\leq g+q\\,\\sigma$ with probability\n"
        "at least $1-\\alpha$", ORANGE)
    _arrow(ax, (9.0, 7.1), (9.6, 7.1))
    _arrow(ax, (12.7, 7.1), (13.4, 7.1))
    _arrow(ax, (14.95, 6.1), (14.95, 5.1))
    _arrow(ax, (14.95, 3.35), (14.95, 2.65))
    _arrow(ax, (9.0, 1.66), (11.2, 1.66))
    handles = [Patch(facecolor=BLUE, alpha=0.85, label="Seen, outcome known ($k$)"),
               Patch(facecolor=BLUE, alpha=0.28, label="Seen, no outcome yet ($s-k$)"),
               Patch(facecolor=ORANGE, alpha=0.75, label="Next $m$ patients (target)"),
               Patch(facecolor=LIGHT, alpha=0.35, label="Later admissions (not used)")]
    ax.legend(handles=handles, loc="lower center", ncols=4, frameon=False, fontsize=7.6,
              bbox_to_anchor=(0.5, 0.0), handlelength=1.4, columnspacing=1.4)
    if name:
        save(fig, name)
    return fig


def _reference(ax: plt.Axes, axis: str = "y") -> None:
    line = ax.axhline if axis == "y" else ax.axvline
    line(NOMINAL, color=INK, linewidth=0.9, zorder=1)


def simulation() -> None:
    sim = load("simulation.json")
    at = {(r["scenario"], r["method"], r["look"]): r["coverage"] for r in sim["rows"]
          if r["loss"] == "brier" and r["horizon"] == 100}
    looks, outcomes = ("50/0", "100/50", "200/150", "400/350"), ("0", "50", "150", "350")
    fig, axes = plt.subplots(2, 3, figsize=(17 * CM, 9.6 * CM), sharex=True, sharey=True)
    for ax, (scenario, title) in zip(axes.flat, SCENARIOS.items(), strict=True):
        _style(ax)
        _reference(ax)
        for method, (colour, marker, line, label) in SERIES.items():
            ax.plot(range(4), [at[scenario, method, k] for k in looks], line, color=colour,
                    marker=marker, markersize=5.5, markeredgecolor="white", markeredgewidth=0.6,
                    linewidth=1.6, label=label)
        ax.set_title(title, loc="left", color=INK)
        ax.set_xticks(range(4), outcomes)
        ax.set_ylim(0.6, 1.0)
        ax.set_xlim(-0.3, 3.3)
    axes[0, 0].text(3.25, 0.925, "line: nominal 0.90", fontsize=7.5, color=INK, ha="right",
                    va="bottom")
    fig.supxlabel("Local outcomes known at the look", fontsize=8.5)
    fig.supylabel("Coverage (simulated)", fontsize=8.5)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=3, frameon=False)
    save(fig, "Fig2")


def grid() -> None:
    cells = load("saeh_confirmatory.json")["cells"]
    fig, axes = plt.subplots(1, 3, figsize=(17 * CM, 7.2 * CM), sharex=True, sharey=True)
    names = list(METHODS)
    offsets = np.linspace(-0.26, 0.26, len(cells))
    for ax, look in zip(axes, LOOKS, strict=True):
        _style(ax)
        ax.grid(axis="y", visible=False)
        _reference(ax, "x")
        ax.axvline(CRITERION, color=INK, linewidth=0.8, linestyle=(0, (4, 3)), zorder=1)
        for i, method in enumerate(names):
            if method == "local" and look == "50/0":
                ax.text(0.82, i, "needs outcomes", fontsize=7.5, color=GREY, ha="center",
                        va="center")
                continue
            values = np.array([c["metrics"][f"{method}|{look}"]["coverage"] for c in cells])
            colour = BLUE if method == "replay" else GREY
            ax.scatter(values, i + offsets, s=13, color=colour, alpha=0.75, linewidths=0,
                       zorder=3)
        seen, known = look.split("/")
        ax.set_title(f"{seen} seen, {known} outcomes", loc="left", color=INK)
        ax.set_xlim(0.76, 0.95)
    axes[0].set_yticks(range(len(names)), [METHODS[m] for m in names])
    axes[0].invert_yaxis()
    fig.supxlabel("Coverage (solid line: nominal 0.90; dashed line: registered criterion 0.88)",
                  fontsize=8.5)
    save(fig, "Fig3")


def groups() -> None:
    res = load("saeh_confirmatory.json")
    fig, (left, right) = plt.subplots(1, 2, figsize=(17 * CM, 6.8 * CM), sharey=True,
                                      width_ratios=(1.1, 1))
    for ax in (left, right):
        _style(ax)
        ax.grid(axis="x", visible=False)
        _reference(ax)
    x = np.array([0, 1, 2, 3.7, 4.7, 5.7])
    values = [t["coverage"] for g in ("size", "mean_risk") for t in res["by_group"][g]]
    left.scatter(x, values, s=46, color=BLUE, edgecolor="white", linewidths=0.6, zorder=3)
    for a, b in zip(x, values, strict=True):
        left.annotate(f"{b:.3f}", (a, b), (0, 7), textcoords="offset points", fontsize=7.8,
                      color=INK, ha="center")
    left.set_xticks(x, ["Smallest\nthird", "Middle\nthird", "Largest\nthird", "Lowest\nthird",
                        "Middle\nthird", "Highest\nthird"])
    left.set_xlim(-0.6, 6.3)
    for centre, text in ((1, "Hospital size"), (4.7, "Mean predicted risk")):
        left.text(centre, 0.655, text, ha="center", fontsize=8.5, color=INK)
    left.set_title("(a) Within the network", loc="left", color=INK)
    regions = res["held_out_regions"]
    order = sorted(regions, key=lambda r: regions[r]["replay"])
    for j, (method, (colour, marker, _, label)) in enumerate(SERIES.items()):
        right.scatter(np.arange(4) + 0.2 * (j - 1), [regions[r][method] for r in order], s=46,
                      color=colour, marker=marker, edgecolor="white", linewidths=0.6, zorder=3,
                      label=label)
    right.set_xticks(range(4), [f"{REGIONS[r]}\n({regions[r]['n_hospitals']})" for r in order])
    right.set_title("(b) Region left out of calibration", loc="left", color=INK)
    right.legend(loc="lower right", frameon=False, handletextpad=0.3)
    left.set_ylim(0.64, 1.0)
    left.set_ylabel("Coverage before any outcome")
    save(fig, "Fig4")


def graphical_abstract() -> None:
    fig = concept(name="")
    _save(fig, OUT / "Graphical_abstract.tiff", fixed_size=True)


def main() -> int:
    with plt.rc_context({**PRINT_STYLE, "pdf.fonttype": 42}):
        concept()
        simulation()
        grid()
        groups()
        graphical_abstract()
    print(f"Wrote figures to {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
