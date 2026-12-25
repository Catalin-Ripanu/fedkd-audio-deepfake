"""Shared IEEE figure style + validated palettes (all paper figures import this).

Palettes are Okabe-Ito subsets, machine-validated (dataviz six-checks,
2026-07-12): class pair CVD worst-pair dE 91.9 (PASS all); 5-slot family set
CVD 17.9 (PASS) with a contrast WARN on orange/pink/sky vs white -> the
required relief is provided everywhere by direct labels + a second encoding
(linestyle / marker / hatch), so no figure relies on color alone. Colors are
ENTITY-STABLE: a method family keeps its color in every figure of the paper.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# class identity (bona-fide vs spoof) — used by histograms, t-SNE, shift maps
CLASS_COLORS = {"bona-fide": "#0072B2", "spoof": "#D55E00"}
SPOOF_HATCH = "///"  # grayscale/print relief for the spoof distribution

# method families — fixed assignment, never cycled
FAMILY_COLORS = {
    "centralized": "#0072B2",
    "kd": "#E69F00",
    "fl": "#009E73",
    "fedkd": "#CC79A7",
    "dp": "#56B4E9",
}
FAMILY_LINESTYLES = {
    "centralized": "-",
    "kd": (0, (4, 1.5)),
    "fl": (0, (1, 1)),
    "fedkd": (0, (4, 1.5, 1, 1.5)),
    "dp": (0, (2, 1)),
}

INK = "#1a1a2e"
MUTED = "#6b6b7b"
GRID = "#dddddd"
CHANCE = "#888888"

COLUMN_W = 3.5   # IEEE single column (inches)
PAGE_W = 7.16    # IEEE full text width


def family_of(exp_name: str) -> str:
    """Map a results/<exp> dir name to its method family."""
    e = exp_name.lower()
    if e.startswith("dp_"):
        return "dp"
    if "fl_kd" in e or e.startswith("flkd"):
        return "fedkd"
    if e.startswith(("fl_", "fed")):
        return "fl"
    if e.startswith(("kd_", "mtkd")):
        return "kd"
    return "centralized"


def apply_ieee_style() -> None:
    plt.rcParams.update({
        "font.size": 7,
        "axes.labelsize": 7,
        "axes.titlesize": 7.5,
        "xtick.labelsize": 6,
        "ytick.labelsize": 6,
        "legend.fontsize": 6,
        "lines.linewidth": 1.3,
        "axes.linewidth": 0.6,
        "grid.color": GRID,
        "grid.linewidth": 0.5,
        "axes.edgecolor": MUTED,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "figure.dpi": 300,
        "savefig.bbox": "tight",
        # IEEE PDF-eXpress requires embedded Type-1/42 fonts
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def save(fig, out: str | Path) -> Path:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    print(f"wrote {out}")
    return out
