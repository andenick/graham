#!/usr/bin/env python3
"""F05: Zombie firm share over time."""

from pathlib import Path

import pandas as pd

from style import setup_style, add_recession_shading, add_source_note, save_figure, COLORS

import matplotlib.pyplot as plt

DATA = Path(__file__).parent.parent / "S04" / "data" / "C02_zombie_firms.csv"
MIN_YEAR = 2008


def run():
    setup_style()
    df = pd.read_csv(DATA)
    df = df[(df["fiscal_year"] >= MIN_YEAR) & (df["n_firms_with_debt"] >= 100)]

    fig, ax = plt.subplots()
    add_recession_shading(ax, df["fiscal_year"].min(), df["fiscal_year"].max())

    ax.plot(df["fiscal_year"], df["zombie_share_firms"] * 100, color=COLORS["secondary"],
            linewidth=2.5, marker="o", markersize=5, label="Share of firms")

    if "zombie_share_assets" in df.columns:
        ax.plot(df["fiscal_year"], df["zombie_share_assets"] * 100, color=COLORS["tertiary"],
                linewidth=2, linestyle="--", label="Share of assets")

    ax.set_xlabel("Year")
    ax.set_ylabel("Zombie Share (%)")
    ax.set_title("Zombie Firms: Cannot Cover Interest from Operating Income", fontsize=14, fontweight="bold")
    ax.legend(framealpha=0.9)
    ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))

    add_source_note(ax)
    save_figure(fig, "F05_zombie_firms")


if __name__ == "__main__":
    run()
