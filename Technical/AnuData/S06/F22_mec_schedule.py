#!/usr/bin/env python3
"""F22: MEC schedule — Keynes's demand curve for capital, 3 years compared."""

from pathlib import Path

import pandas as pd

from style import setup_style, add_source_note, save_figure, COLORS

import matplotlib.pyplot as plt

DATA_DIR = Path(__file__).parent.parent / "S10" / "data"


def run():
    setup_style()

    years = [2008, 2015, 2024]
    year_colors = {2008: COLORS["tertiary"], 2015: COLORS["accent"], 2024: COLORS["secondary"]}
    year_styles = {2008: "-", 2015: "--", 2024: "-"}

    fig, ax = plt.subplots(figsize=(12, 7))

    for year in years:
        path = DATA_DIR / f"F06_mec_curve_{year}.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path)
        if df.empty:
            continue

        ax.plot(df["cumulative_capex_bn"], df["aec"] * 100,
                color=year_colors[year], linewidth=2.5, linestyle=year_styles[year],
                label=f"MEC Schedule {year} (n={len(df):,})", alpha=0.9)

        wacc_median = df["wacc"].median()
        if pd.notna(wacc_median):
            ax.axhline(wacc_median * 100, color=year_colors[year],
                      linewidth=1, linestyle=":", alpha=0.5)

    # Aggregate WACC reference line
    agg_path = DATA_DIR / "F06_mec_aggregate.csv"
    if agg_path.exists():
        agg = pd.read_csv(agg_path)
        recent_wacc = agg[agg["fiscal_year"] == 2024]["wacc_median"].iloc[0] if 2024 in agg["fiscal_year"].values else 0.05
        ax.axhline(recent_wacc * 100, color="black", linewidth=2, linestyle="--",
                  alpha=0.7, label=f"WACC 2024 ({recent_wacc*100:.1f}%)")

    ax.set_xlabel("Cumulative Capital Expenditure ($ Billions)")
    ax.set_ylabel("Average Efficiency of Capital — AEC (%)")
    ax.set_title("Keynes's MEC Schedule: The Demand Curve for Investment", fontsize=14, fontweight="bold")
    ax.set_ylim(-20, 40)
    ax.axhline(0, color="black", linewidth=0.5, alpha=0.3)
    ax.legend(fontsize=9, framealpha=0.9, loc="upper right")

    ax.annotate("Firms above WACC line\nshould invest →",
                xy=(50, recent_wacc * 100 + 3), fontsize=9, color="#7f8c8d", style="italic")
    ax.annotate("← Firms below WACC line\ndestroy value by investing",
                xy=(50, recent_wacc * 100 - 5), fontsize=9, color="#7f8c8d", style="italic")

    add_source_note(ax, "Source: SEC EDGAR XBRL | MEC = Operating Income / Total Assets")
    save_figure(fig, "F22_mec_schedule")


if __name__ == "__main__":
    run()
