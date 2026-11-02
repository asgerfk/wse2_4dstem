"""Report figure style, carried over from the BSc thesis figures.

Figures are authored at their printed size so font sizes are physical points in the PDF.
"""
from __future__ import annotations

TEXTWIDTH_IN = 418.25368 / 72.27     # LaTeX \textwidth (pt) → inches; update for the new report template


def apply_style() -> None:
    """Set the global matplotlib rcParams (sans-serif fonts, sizes, dotted grids)."""
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.size": 9,
        "axes.titlesize": 9,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "legend.frameon": False,
        "axes.grid": True,
        "grid.linestyle": ":",
        "grid.alpha": 0.5,
        "axes.linewidth": 0.8,
        "figure.dpi": 200,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })


def figure(width_frac: float = 1.0, aspect: float = 0.72, **subplots_kwargs):
    """``plt.subplots`` sized to `width_frac` × textwidth; returns (fig, axes)."""
    import matplotlib.pyplot as plt

    apply_style()
    width = TEXTWIDTH_IN * width_frac
    return plt.subplots(figsize=(width, width * aspect), **subplots_kwargs)
