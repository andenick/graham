#!/usr/bin/env python3
"""F06: Revenue concentration (CR4) by sector over time."""

from pathlib import Path

import pandas as pd

from style import setup_style, add_source_note, save_figure, SECTOR_COLORS

import matplotlib.pyplot as plt

DATA = Path(__file__).parent.parent / "S04" / "data" / "C01_concentration.csv"
MIN_YEAR = 2010
TOP_SECTORS = 8


def run():
    setup_style()
    df = pd.read_csv(DATA)
    df = df[df["fiscal_year"] >= MIN_YEAR]

    latest = df[df["fiscal_year"] == df["fiscal_year"].max()]
    top = latest.nlargest(TOP_SECTORS, "cr4")["sector"].tolist()
    df = df[df["sector"].isin(top)]

    fig, ax = plt.subplots(figsize=(12, 7))

    for i, sector in enumerate(top):
        sdf = df[df["sector"] == sector].sort_values("fiscal_year")
        ax.plot(sdf["fiscal_year"], sdf["cr4"] * 100,
                color=SECTOR_COLORS[i % len(SECTOR_COLORS)],
                linewidth=1.8, marker=".", markersize=4, label=sector)

    ax.set_xlabel("Year")
    ax.set_ylabel("CR4 (%)")
    ax.set_title("Revenue Concentration (CR4) by Sector", fontsize=14, fontweight="bold")
    ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.02, 0.5), framealpha=0.9)
    ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    ax.set_ylim(0, 105)

    add_source_note(ax)
    save_figure(fig, "F06_concentration")


if __name__ == "__main__":
    run()
