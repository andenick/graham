#!/usr/bin/env python3
"""F04: Investment drought — aggregate replacement ratio over time."""

from pathlib import Path

import pandas as pd

from style import setup_style, add_recession_shading, add_source_note, save_figure, COLORS

import matplotlib.pyplot as plt

DATA = Path(__file__).parent.parent / "S03" / "data" / "B01_investment_drought.csv"
MIN_YEAR = 2008


def run():
    setup_style()
    df = pd.read_csv(DATA)
    df = df[df["fiscal_year"] >= MIN_YEAR]

    agg = df.groupby("fiscal_year").agg(
        total_capex=("total_capex", "sum"),
        total_dep=("total_depreciation", "sum"),
        n_firms=("n_firms", "sum"),
    ).reset_index()
    agg["replacement_ratio"] = agg["total_capex"] / agg["total_dep"]

    fig, ax = plt.subplots()
    add_recession_shading(ax, agg["fiscal_year"].min(), agg["fiscal_year"].max())

    ax.plot(agg["fiscal_year"], agg["replacement_ratio"], color=COLORS["primary"],
            linewidth=2.5, marker="o", markersize=5)
    ax.fill_between(agg["fiscal_year"], 1.0, agg["replacement_ratio"],
                    where=agg["replacement_ratio"] >= 1.0,
                    alpha=0.15, color=COLORS["quaternary"], interpolate=True)
    ax.fill_between(agg["fiscal_year"], 1.0, agg["replacement_ratio"],
                    where=agg["replacement_ratio"] < 1.0,
                    alpha=0.15, color=COLORS["secondary"], interpolate=True)

    ax.axhline(1.0, color="black", linewidth=1.5, linestyle="--", alpha=0.7)
    ax.annotate("Net investment = 0", xy=(agg["fiscal_year"].max(), 1.0),
                fontsize=9, color="#7f8c8d", ha="right", va="bottom")

    ax.set_xlabel("Year")
    ax.set_ylabel("CapEx / Depreciation")
    ax.set_title("Investment Drought: Replacement Ratio", fontsize=14, fontweight="bold")
    ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))

    add_source_note(ax)
    save_figure(fig, "F04_investment_drought")


if __name__ == "__main__":
    run()
