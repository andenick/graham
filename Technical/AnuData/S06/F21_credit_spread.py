#!/usr/bin/env python3
"""F21: Credit spread over fed funds by size quartile, over time."""

from pathlib import Path

import pandas as pd

from style import setup_style, add_recession_shading, add_source_note, save_figure, COLORS

import matplotlib.pyplot as plt

DATA = Path(__file__).parent.parent / "S10" / "data" / "F05_debt_market.csv"


def run():
    setup_style()
    df = pd.read_csv(DATA)

    size_data = df[df["group_type"] == "size_quartile"]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 9), sharex=True)

    # Top: implied Rd by size quartile
    colors = {"Q1_small": COLORS["secondary"], "Q2": COLORS["accent"],
              "Q3": COLORS["tertiary"], "Q4_large": COLORS["quaternary"]}

    for sq in ["Q1_small", "Q2", "Q3", "Q4_large"]:
        sub = size_data[size_data["group_value"] == sq].sort_values("fiscal_year")
        if not sub.empty:
            add_recession_shading(ax1, sub["fiscal_year"].min(), sub["fiscal_year"].max())
            ax1.plot(sub["fiscal_year"], sub["implied_rd_median"] * 100,
                    color=colors.get(sq, COLORS["gray"]), linewidth=2, label=sq, marker=".", markersize=4)

    ff = size_data.drop_duplicates("fiscal_year").sort_values("fiscal_year")
    ax1.plot(ff["fiscal_year"], ff["fed_funds"] * 100, color="black",
            linewidth=1.5, linestyle="--", label="Fed Funds Rate", alpha=0.6)

    ax1.set_ylabel("Rate (%)")
    ax1.set_title("Implied Cost of Debt by Firm Size vs. Fed Funds Rate", fontsize=14, fontweight="bold")
    ax1.legend(fontsize=8, framealpha=0.9)

    # Bottom: credit spread by Z-zone
    z_data = df[df["group_type"] == "z_zone"]
    z_colors = {"safe": COLORS["quaternary"], "gray": COLORS["accent"], "distress": COLORS["secondary"]}

    for zz in ["safe", "gray", "distress"]:
        sub = z_data[z_data["group_value"] == zz].sort_values("fiscal_year")
        if not sub.empty:
            add_recession_shading(ax2, sub["fiscal_year"].min(), sub["fiscal_year"].max())
            ax2.plot(sub["fiscal_year"], sub["credit_spread_median"] * 100,
                    color=z_colors.get(zz, COLORS["gray"]), linewidth=2, label=f"{zz.title()} (Z-score)", marker=".", markersize=4)

    ax2.axhline(0, color="black", linewidth=1, linestyle="--", alpha=0.3)
    ax2.set_xlabel("Year")
    ax2.set_ylabel("Credit Spread over Fed Funds (%)")
    ax2.set_title("Credit Spread by Financial Health (Altman Z-Score Zone)", fontsize=12)
    ax2.legend(fontsize=8, framealpha=0.9)
    ax2.xaxis.set_major_locator(plt.MaxNLocator(integer=True))

    add_source_note(ax2)
    fig.tight_layout()
    save_figure(fig, "F21_credit_spread")


if __name__ == "__main__":
    run()
