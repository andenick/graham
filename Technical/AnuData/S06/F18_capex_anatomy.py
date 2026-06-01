#!/usr/bin/env python3
"""F18: Maintenance vs growth capex — stacked area chart."""

from pathlib import Path

import pandas as pd

from style import setup_style, add_recession_shading, add_source_note, save_figure, COLORS

import matplotlib.pyplot as plt

DATA = Path(__file__).parent.parent / "S10" / "data" / "F02_capex_anatomy.csv"
MIN_YEAR = 2008


def run():
    setup_style()
    df = pd.read_csv(DATA)
    df = df[df["fiscal_year"] >= MIN_YEAR]

    agg = df.groupby("fiscal_year").agg(
        maintenance=("total_maintenance_bn", "sum"),
        growth=("total_growth_bn", "sum"),
        total=("total_capex_bn", "sum"),
    ).reset_index()
    agg = agg[agg["total"] > 10]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 9), sharex=True)

    add_recession_shading(ax1, agg["fiscal_year"].min(), agg["fiscal_year"].max())
    ax1.stackplot(agg["fiscal_year"], agg["maintenance"], agg["growth"],
                  colors=[COLORS["gray"], COLORS["quaternary"]],
                  labels=["Maintenance (= depreciation)", "Growth (net new)"], alpha=0.8)
    ax1.set_ylabel("$ Billions")
    ax1.set_title("Capital Expenditure: Maintenance vs. Growth", fontsize=14, fontweight="bold")
    ax1.legend(loc="upper left", framealpha=0.9)

    add_recession_shading(ax2, agg["fiscal_year"].min(), agg["fiscal_year"].max())
    growth_share = agg["growth"] / agg["total"] * 100
    ax2.plot(agg["fiscal_year"], growth_share, color=COLORS["quaternary"], linewidth=2.5, marker="o", markersize=5)
    ax2.fill_between(agg["fiscal_year"], growth_share, alpha=0.15, color=COLORS["quaternary"])
    ax2.axhline(50, color="black", linewidth=1, linestyle="--", alpha=0.3)
    ax2.set_xlabel("Year")
    ax2.set_ylabel("Growth CapEx Share (%)")
    ax2.set_title("Share of CapEx That Is Expansionary", fontsize=12)
    ax2.xaxis.set_major_locator(plt.MaxNLocator(integer=True))

    add_source_note(ax2)
    fig.tight_layout()
    save_figure(fig, "F18_capex_anatomy")


if __name__ == "__main__":
    run()
