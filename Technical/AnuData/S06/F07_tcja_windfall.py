#!/usr/bin/env python3
"""F07: TCJA windfall — effective tax rate before/after 2017 Tax Cuts."""

from pathlib import Path

import pandas as pd

from style import setup_style, add_recession_shading, add_source_note, save_figure, COLORS

import matplotlib.pyplot as plt

TAX_DATA = Path(__file__).parent.parent / "S02" / "data" / "A04_tax_incidence.csv"
MIN_YEAR = 2008


def run():
    setup_style()
    df = pd.read_csv(TAX_DATA)
    df = df[df["fiscal_year"] >= MIN_YEAR]

    # Aggregate across sectors: firm-count weighted average of median ETR per year
    agg = df.groupby("fiscal_year").apply(
        lambda g: pd.Series({
            "etr_weighted": (g["etr_median"] * g["n_firms"]).sum() / g["n_firms"].sum(),
            "etr_p25": (g["etr_p25"] * g["n_firms"]).sum() / g["n_firms"].sum(),
            "etr_p75": (g["etr_p75"] * g["n_firms"]).sum() / g["n_firms"].sum(),
            "n_firms": g["n_firms"].sum(),
        })
    ).reset_index()
    agg = agg[agg["n_firms"] >= 100]

    fig, ax = plt.subplots()
    add_recession_shading(ax, agg["fiscal_year"].min(), agg["fiscal_year"].max())

    ax.fill_between(agg["fiscal_year"], agg["etr_p25"] * 100, agg["etr_p75"] * 100,
                    alpha=0.15, color=COLORS["primary"], label="IQR (P25-P75)")
    ax.plot(agg["fiscal_year"], agg["etr_weighted"] * 100, color=COLORS["primary"],
            linewidth=2.5, marker="o", markersize=5, label="Weighted median ETR")

    ax.axvline(2017.5, color=COLORS["secondary"], linewidth=2, linestyle="--", alpha=0.7)

    pre = agg[agg["fiscal_year"] <= 2017]["etr_weighted"].mean() * 100
    post = agg[agg["fiscal_year"] >= 2018]["etr_weighted"].mean() * 100
    ax.annotate(f"TCJA\npre: {pre:.1f}%  post: {post:.1f}%",
                xy=(2017.5, ax.get_ylim()[1] if ax.get_ylim()[1] > 0 else 35),
                xytext=(2019, pre + 3),
                fontsize=10, color=COLORS["secondary"], fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=COLORS["secondary"], alpha=0.7))

    ax.set_xlabel("Year")
    ax.set_ylabel("Effective Tax Rate (%)")
    ax.set_title("Corporate Effective Tax Rate: TCJA Impact", fontsize=14, fontweight="bold")
    ax.legend(framealpha=0.9, loc="lower left")
    ax.xaxis.set_major_locator(plt.MaxNLocator(integer=True))

    add_source_note(ax)
    save_figure(fig, "F07_tcja_windfall")


if __name__ == "__main__":
    run()
