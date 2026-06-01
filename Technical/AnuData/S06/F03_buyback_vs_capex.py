#!/usr/bin/env python3
"""F03: Buybacks vs capital expenditure — stacked area chart."""

from pathlib import Path

import pandas as pd

from style import setup_style, add_recession_shading, add_source_note, save_figure, COLORS

import matplotlib.pyplot as plt

DATA = Path(__file__).parent.parent / "S03" / "data" / "B02_buyback_economy.csv"
MIN_YEAR = 2008


def run():
    setup_style()
    df = pd.read_csv(DATA)
    df = df[(df["fiscal_year"] >= MIN_YEAR) & (df["n_firms"] >= 100)]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 9), sharex=True)

    # Top: absolute values
    add_recession_shading(ax1, df["fiscal_year"].min(), df["fiscal_year"].max())
    ax1.bar(df["fiscal_year"] - 0.2, df["total_capex_bn"], width=0.4,
            color=COLORS["tertiary"], label="Capital Expenditure", alpha=0.85)
    ax1.bar(df["fiscal_year"] + 0.2, df["total_buybacks_bn"], width=0.4,
            color=COLORS["secondary"], label="Buybacks", alpha=0.85)
    ax1.set_ylabel("$ Billions")
    ax1.set_title("Corporate Cash Allocation: Buybacks vs. Investment", fontsize=14, fontweight="bold")
    ax1.legend(framealpha=0.9)

    # Bottom: ratio
    add_recession_shading(ax2, df["fiscal_year"].min(), df["fiscal_year"].max())
    ratio = df["buyback_to_capex"].clip(upper=3)
    ax2.plot(df["fiscal_year"], ratio * 100, color=COLORS["secondary"], linewidth=2.5, marker="o", markersize=4)
    ax2.axhline(100, color="black", linewidth=1, linestyle="--", alpha=0.5)
    ax2.set_xlabel("Year")
    ax2.set_ylabel("Buyback / CapEx (%)")
    ax2.set_title("Buyback-to-Investment Ratio", fontsize=12)
    ax2.xaxis.set_major_locator(plt.MaxNLocator(integer=True))

    add_source_note(ax2)
    fig.tight_layout()
    save_figure(fig, "F03_buyback_vs_capex")


if __name__ == "__main__":
    run()
