#!/usr/bin/env python3
"""F02: Secular profit rate (economy-wide ROA) with recession shading."""

from pathlib import Path

import pandas as pd

from style import setup_style, add_recession_shading, add_source_note, save_figure, COLORS

import matplotlib.pyplot as plt

DATA = Path(__file__).parent.parent / "S02" / "data" / "A02_secular_profit_rate.csv"
MIN_YEAR = 2008


def run():
    setup_style()
    df = pd.read_csv(DATA)
    df = df[(df["fiscal_year"] >= MIN_YEAR) & (df["n_firms"] >= 100)]

    fig, ax = plt.subplots()
    add_recession_shading(ax, df["fiscal_year"].min(), df["fiscal_year"].max())

    ax.plot(df["fiscal_year"], df["operating_rate"] * 100, color=COLORS["primary"],
            linewidth=2.5, label="Operating rate (OI/TA)")
    ax.plot(df["fiscal_year"], df["roa"] * 100, color=COLORS["tertiary"],
            linewidth=2, linestyle="--", label="ROA (NI/TA)")

    if "roa_nonfin" in df.columns:
        nf = df.dropna(subset=["roa_nonfin"])
        if not nf.empty:
            ax.plot(nf["fiscal_year"], nf["roa_nonfin"] * 100, color=COLORS["quaternary"],
                    linewidth=1.5, linestyle=":", label="Non-financial ROA")

    ax.set_xlabel("Year")
    ax.set_ylabel("Rate (%)")
    ax.set_title("Economy-Wide Profit Rate", fontsize=14, fontweight="bold")
    ax.legend(framealpha=0.9)
    ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
    ax.axhline(0, color="black", linewidth=0.5, alpha=0.3)

    add_source_note(ax)
    save_figure(fig, "F02_secular_profit_rate")


if __name__ == "__main__":
    run()
