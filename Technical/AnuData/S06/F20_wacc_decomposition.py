#!/usr/bin/env python3
"""F20: WACC decomposition — cost of equity vs cost of debt by sector."""

from pathlib import Path

import pandas as pd

from style import setup_style, add_source_note, save_figure, COLORS, SECTOR_COLORS

import matplotlib.pyplot as plt
import numpy as np

DATA = Path(__file__).parent.parent / "S10" / "data" / "F04_wacc.csv"


def run():
    setup_style()
    df = pd.read_csv(DATA)
    recent = df[df["fiscal_year"] >= 2020]

    summary = recent.groupby("sector").agg(
        wacc=("wacc_median", "median"),
        re=("re_median", "median"),
        rd=("rd_median", "median"),
        vc=("pct_value_creators", "mean"),
    ).sort_values("wacc", ascending=True)

    fig, ax = plt.subplots(figsize=(12, 7))

    y_pos = np.arange(len(summary))
    ax.barh(y_pos, summary["rd"] * 100, height=0.6, color=COLORS["tertiary"],
            label="After-tax Cost of Debt (Rd)", alpha=0.85)
    ax.barh(y_pos, (summary["re"] - summary["rd"]) * 100, height=0.6,
            left=summary["rd"] * 100, color=COLORS["secondary"],
            label="Cost of Equity Premium (Re - Rd)", alpha=0.85)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(summary.index, fontsize=9)
    ax.set_xlabel("Rate (%)")
    ax.set_title("WACC Decomposition by Sector (2020-2025)", fontsize=14, fontweight="bold")
    ax.legend(loc="lower right", framealpha=0.9)

    for i, (_, row) in enumerate(summary.iterrows()):
        ax.text(row["wacc"] * 100 + 0.2, i, f'{row["wacc"]*100:.1f}%',
                va="center", fontsize=8, fontweight="bold")

    add_source_note(ax)
    fig.tight_layout()
    save_figure(fig, "F20_wacc_decomposition")


if __name__ == "__main__":
    run()
