"""Shared plotting style for Graham Securities Analysis figures."""

from pathlib import Path

import matplotlib.pyplot as plt

FIG_DIR = Path(__file__).parent / "figures"

NBER_RECESSIONS = [
    (2001, 2001),
    (2007, 2009),
    (2020, 2020),
]

COLORS = {
    "primary": "#2c3e50",
    "secondary": "#e74c3c",
    "tertiary": "#3498db",
    "quaternary": "#27ae60",
    "accent": "#f39c12",
    "gray": "#95a5a6",
    "light": "#ecf0f1",
}

SECTOR_COLORS = [
    "#2c3e50", "#e74c3c", "#3498db", "#27ae60", "#f39c12",
    "#9b59b6", "#1abc9c", "#e67e22", "#34495e", "#c0392b",
    "#2980b9", "#16a085", "#f1c40f", "#8e44ad", "#d35400",
]


def setup_style():
    plt.rcParams.update({
        "figure.figsize": (10, 6),
        "figure.dpi": 150,
        "font.family": "serif",
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.3,
        "grid.linestyle": "--",
    })


def add_recession_shading(ax, year_min: int, year_max: int):
    for start, end in NBER_RECESSIONS:
        if end >= year_min and start <= year_max:
            ax.axvspan(
                max(start, year_min) - 0.5,
                min(end, year_max) + 0.5,
                alpha=0.12, color="#e74c3c", zorder=0,
            )


def add_source_note(ax, text: str = "Source: SEC EDGAR XBRL"):
    ax.annotate(
        text, xy=(0, -0.12), xycoords="axes fraction",
        fontsize=8, color="#7f8c8d", style="italic",
    )


def save_figure(fig, name: str):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        path = FIG_DIR / f"{name}.{ext}"
        fig.savefig(path, bbox_inches="tight", dpi=200)
    print(f"  Saved: {FIG_DIR / name}.png + .pdf")
    plt.close(fig)
