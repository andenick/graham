#!/usr/bin/env python3
"""F01: Profit rate dispersion (CV of sectoral rates) over time."""

from pathlib import Path

import pandas as pd

from style import setup_style, add_recession_shading, add_source_note, save_figure, COLORS

import matplotlib.pyplot as plt

DATA = Path(__file__).parent.parent / "S02" / "data" / "A01_profit_rate_dispersion.csv"
MIN_YEAR = 2008


def run():
    setup_style()
    df = pd.read_csv(DATA)
    df = df[df["fiscal_year"] >= MIN_YEAR].dropna(subset=["cv"])

    fig, ax = plt.subplots()
    add_recession_shading(ax, df["fiscal_year"].min(), df["fiscal_year"].max())

    ax.plot(df["fiscal_year"], df["cv"], color=COLORS["primary"], linewidth=2.5, marker="o", markersize=4)
    ax.fill_between(df["fiscal_year"], df["cv"], alpha=0.1, color=COLORS["primary"])

    ax.set_xlabel("Year")
    ax.set_ylabel("Coefficient of Variation")
    ax.set_title("Cross-Sector Profit Rate Dispersion (CV)", fontsize=14, fontweight="bold")
    ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))

    add_source_note(ax)
    save_figure(fig, "F01_profit_rate_dispersion")


if __name__ == "__main__":
    run()
