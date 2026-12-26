"""Shared figure helpers (colours, styling, 600-dpi TIFF export) and the Fig. 1 workflow.

The data figures are drawn by scripts/make_figures.py from aggregate exports only.
"""

from __future__ import annotations

import io
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from PIL import Image

FIG_DPI = 600
BLUE = "#2C6EAA"
ORANGE = "#D97706"
GREY = "#6B7280"


def _save(fig: plt.Figure, path: Path, *, fixed_size: bool = False) -> None:
    """Write an RGB 600-dpi TIFF; ``fixed_size`` keeps the exact figure width for print."""
    path.parent.mkdir(parents=True, exist_ok=True)
    buffer = io.BytesIO()
    fig.savefig(
        buffer,
        dpi=FIG_DPI,
        format="png",
        bbox_inches=None if fixed_size else "tight",
        facecolor="white",
    )
    plt.close(fig)
    with Image.open(buffer) as image:
        image.convert("RGB").save(path, dpi=(FIG_DPI, FIG_DPI), compression="tiff_lzw")


def _style(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(alpha=0.18, linewidth=0.7)
    ax.set_axisbelow(True)


def concept_figure(output: Path) -> None:
    """Workflow: what is learned from labelled hospitals, and its use at a new hospital."""
    width, height = 17.0, 8.6  # centimetres, also the drawing coordinates
    fig = plt.figure(figsize=(width / 2.54, height / 2.54), layout="none")
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0, width), ylim=(0, height))
    ax.axis("off")
    ink, muted = "#1F2937", "#4B5563"

    def lane(y: float, title: str, title_y: float, color: str) -> None:
        ax.add_patch(
            FancyBboxPatch((0.25, y), 16.5, 3.65, boxstyle="round,pad=0,rounding_size=0.15",
                           facecolor=color, alpha=0.07, edgecolor="none")
        )
        ax.text(0.6, title_y, title, fontsize=8.5, fontweight="bold", color=ink, va="center")

    def box(x: float, y: float, w: float, head: str, body: str, color: str) -> None:
        ax.add_patch(
            FancyBboxPatch((x, y), w, 2.3, boxstyle="round,pad=0,rounding_size=0.12",
                           facecolor="white", edgecolor=color, linewidth=1.1)
        )
        ax.text(x + w / 2, y + 1.8, head, fontsize=8, fontweight="bold", color=ink,
                ha="center", va="center")
        ax.text(x + w / 2, y + 0.82, body, fontsize=7.5, color=ink, ha="center", va="center",
                linespacing=1.35)

    def arrow(start: tuple[float, float], end: tuple[float, float]) -> None:
        ax.add_patch(
            FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=9, color=muted,
                            linewidth=1.1, shrinkA=0, shrinkB=0)
        )

    top, bottom = 5.0, 1.5
    lane(4.7, "Hospitals with outcome labels", 7.9, BLUE)
    lane(0.45, "New hospital, no outcome labels", 0.9, ORANGE)
    box(0.6, top, 4.5, "Training pool", "Train the clinical model $f_C$\nand the full model $f_F$",
        BLUE)
    box(6.25, top, 4.5, "Forecaster hospitals (B)", "Fit $g(Z)$, a forecast of\nhospital error",
        BLUE)
    box(11.9, top, 4.5, "Calibration hospitals (C)",
        "Conformal quantile $q$ of\nobserved minus forecast error", BLUE)
    box(0.6, bottom, 4.5, "Label-free summary $Z$",
        "Case mix, mean predicted\nrisk, CPD", ORANGE)
    box(6.25, bottom, 4.5, "Scope check", "Is $Z$ typical of the\nlabelled hospitals?", ORANGE)
    box(11.9, bottom, 4.5, "Certificate", "$U = g(Z) + q$, an upper\nbound on hospital error",
        ORANGE)
    for y in (top, bottom):
        for x in (5.1, 10.75):
            arrow((x, y + 1.15), (x + 1.15, y + 1.15))
    for x in (2.85, 8.5, 14.15):
        arrow((x, top), (x, bottom + 2.3))
    ax.text(11.32, bottom + 1.45, "yes", fontsize=7.5, color=muted, ha="center")
    arrow((8.5, bottom), (8.5, 1.1))
    ax.text(8.5, 0.9, "no: abstain and collect local labels", fontsize=7.5, color=ink,
            ha="center", va="center")
    _save(fig, output / "fig1_concept.tiff", fixed_size=True)
