#!/usr/bin/env python3
"""F19: ICR distribution (zombie/stressed/healthy/safe) over time."""

from pathlib import Path

import pandas as pd

from style import setup_style, add_recession_shading, add_source_note, save_figure, COLORS

import matplotlib.pyplot as plt

DATA = Path(__file__).parent.parent / "S10" / "data" / "F03_debt_structure.csv"
MIN_YEAR = 2008


def run():
    setup_style()
    df = pd.read_csv(DATA)
    df = df[df["fiscal_year"] >= MIN_YEAR]

    agg = df.groupby("fiscal_year").agg(
        zombie=("pct_zombie", lambda x: (x * df.loc[x.index, "n_firms"]).sum() / df.loc[x.index, "n_firms"].sum()),
        stressed=("pct_stressed", lambda x: (x * df.loc[x.index, "n_firms"]).sum() / df.loc[x.index, "n_firms"].sum()),
        healthy=("pct_healthy", lambda x: (x * df.loc[x.index, "n_firms"]).sum() / df.loc[x.index, "n_firms"].sum()),
        safe=("pct_safe", lambda x: (x * df.loc[x.index, "n_firms"]).sum() / df.loc[x.index, "n_firms"].sum()),
        n=("n_firms", "sum"),
    ).reset_index()
    agg = agg[agg["n"] >= 100]

    fig, ax = plt.subplots(figsize=(10, 6))
    add_recession_shading(ax, agg["fiscal_year"].min(), agg["fiscal_year"].max())

    ax.stackplot(agg["fiscal_year"],
                 agg["safe"] * 100, agg["healthy"] * 100,
                 agg["stressed"] * 100, agg["zombie"] * 100,
                 colors=[COLORS["quaternary"], COLORS["tertiary"],
                         COLORS["accent"], COLORS["secondary"]],
                 labels=["Safe (ICR > 6)", "Healthy (3-6)", "Stressed (1-3)", "Zombie (< 1)"],
                 alpha=0.85)

    ax.set_xlabel("Year")
    ax.set_ylabel("Share of Firms (%)")
    ax.set_title("Corporate Debt Health: Interest Coverage Distribution", fontsize=14, fontweight="bold")
    ax.legend(loc="upper right", framealpha=0.9, fontsize=9)
    ax.set_ylim(0, 100)
    ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))

    add_source_note(ax)
    save_figure(fig, "F19_debt_landscape")


if __name__ == "__main__":
    run()
