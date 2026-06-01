#!/usr/bin/env python3
"""F17: Cash conversion ratio + accrual ratio over time."""

from pathlib import Path

import pandas as pd

from style import setup_style, add_recession_shading, add_source_note, save_figure, COLORS

import matplotlib.pyplot as plt

DATA = Path(__file__).parent.parent / "S10" / "data" / "F01_fcf_quality.csv"
MIN_YEAR = 2008


def run():
    setup_style()
    df = pd.read_csv(DATA)
    df = df[df["fiscal_year"] >= MIN_YEAR]

    agg = df.groupby("fiscal_year").agg(
        cc=("cash_conversion_median", "median"),
        ar=("accrual_ratio_median", "median"),
        fcf_pos=("pct_fcf_positive", "mean"),
        hq=("pct_high_quality", "mean"),
        n=("n_firms", "sum"),
    ).reset_index()
    agg = agg[agg["n"] >= 100]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 9), sharex=True)

    add_recession_shading(ax1, agg["fiscal_year"].min(), agg["fiscal_year"].max())
    ax1.plot(agg["fiscal_year"], agg["cc"], color=COLORS["primary"], linewidth=2.5, marker="o", markersize=4)
    ax1.axhline(1.0, color="black", linewidth=1, linestyle="--", alpha=0.5)
    ax1.set_ylabel("Cash Conversion Ratio (OCF/NI)")
    ax1.set_title("Earnings Quality: Cash Conversion & Accrual Ratio", fontsize=14, fontweight="bold")
    ax1.annotate("CC = 1.0: earnings fully backed by cash", xy=(agg["fiscal_year"].max(), 1.0),
                fontsize=8, color="#7f8c8d", ha="right", va="bottom")

    add_recession_shading(ax2, agg["fiscal_year"].min(), agg["fiscal_year"].max())
    ax2.plot(agg["fiscal_year"], agg["ar"], color=COLORS["secondary"], linewidth=2.5, marker="o", markersize=4)
    ax2.axhline(0, color="black", linewidth=1, linestyle="--", alpha=0.5)
    ax2.fill_between(agg["fiscal_year"], 0, agg["ar"],
                     where=agg["ar"] > 0, alpha=0.15, color=COLORS["secondary"])
    ax2.fill_between(agg["fiscal_year"], 0, agg["ar"],
                     where=agg["ar"] <= 0, alpha=0.15, color=COLORS["quaternary"])
    ax2.set_xlabel("Year")
    ax2.set_ylabel("Accrual Ratio ((NI-OCF)/TA)")
    ax2.annotate("Below 0 = cash exceeds earnings (good)", xy=(agg["fiscal_year"].max(), ax2.get_ylim()[0]),
                fontsize=8, color="#7f8c8d", ha="right", va="bottom")

    add_source_note(ax2)
    fig.tight_layout()
    save_figure(fig, "F17_fcf_quality")


if __name__ == "__main__":
    run()
