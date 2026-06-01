#!/usr/bin/env python3
"""F08: Firm size inequality — revenue Gini over time."""

from pathlib import Path

import pandas as pd

from style import setup_style, add_recession_shading, add_source_note, save_figure, COLORS

import matplotlib.pyplot as plt

DATA = Path(__file__).parent.parent / "S04" / "data" / "C04_size_distribution.csv"
MIN_YEAR = 2008


def run():
    setup_style()
    df = pd.read_csv(DATA)
    df = df[(df["fiscal_year"] >= MIN_YEAR) & (df["n_firms"] >= 100)]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 9), sharex=True)

    # Top: Gini
    add_recession_shading(ax1, df["fiscal_year"].min(), df["fiscal_year"].max())
    ax1.plot(df["fiscal_year"], df["gini"], color=COLORS["primary"],
             linewidth=2.5, marker="o", markersize=5)
    ax1.set_ylabel("Gini Coefficient")
    ax1.set_title("Firm Size Inequality (Revenue Distribution)", fontsize=14, fontweight="bold")
    ax1.set_ylim(0.8, 1.0)

    # Bottom: top shares
    add_recession_shading(ax2, df["fiscal_year"].min(), df["fiscal_year"].max())
    ax2.plot(df["fiscal_year"], df["top1_share"] * 100, color=COLORS["secondary"],
             linewidth=2, label="Top 1%")
    ax2.plot(df["fiscal_year"], df["top5_share"] * 100, color=COLORS["tertiary"],
             linewidth=2, label="Top 5%")
    ax2.plot(df["fiscal_year"], df["top10_share"] * 100, color=COLORS["quaternary"],
             linewidth=2, label="Top 10%")

    ax2.set_xlabel("Year")
    ax2.set_ylabel("Revenue Share (%)")
    ax2.set_title("Revenue Concentration at the Top", fontsize=12)
    ax2.legend(framealpha=0.9)
    ax2.xaxis.set_major_locator(plt.MaxNLocator(integer=True))

    add_source_note(ax2)
    fig.tight_layout()
    save_figure(fig, "F08_size_inequality")


if __name__ == "__main__":
    run()
