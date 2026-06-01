#!/usr/bin/env python3
"""
H15: Monopsony Power — wage suppression vs efficiency.

If SGA/revenue falls while sector wages stagnate, it suggests monopsony
(market power over workers), not efficiency gains.
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base.parquet"
CR4_FILE = Path(__file__).parent.parent / "S04" / "data" / "C01_concentration.csv"
MIN_YEAR = 2008


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    df = df[(df["fiscal_year"] >= MIN_YEAR) & (df["sector"] != "Unknown")].copy()
    df = df.dropna(subset=["sga_expense", "revenue"])
    df = df[df["revenue"] > 0]
    print(f"Loaded {len(df):,} records")

    # SGA/revenue trend by sector
    df["sga_rev"] = df["sga_expense"] / df["revenue"]
    sector_yr = df.groupby(["sector", "fiscal_year"]).agg(
        sga_rev_median=("sga_rev", "median"),
        n_firms=("cik", "nunique"),
    ).reset_index()

    # Merge CR4
    if CR4_FILE.exists():
        cr4 = pd.read_csv(CR4_FILE)
        sector_cr4 = cr4.groupby(["sector", "fiscal_year"])["cr4"].first().reset_index()
        sector_yr = sector_yr.merge(sector_cr4, on=["sector", "fiscal_year"], how="left")

    # Compute SGA/revenue trend slope per sector
    from scipy.stats import linregress
    results = []
    for sector in sector_yr["sector"].unique():
        sub = sector_yr[sector_yr["sector"] == sector].dropna(subset=["sga_rev_median"])
        if len(sub) < 5:
            continue
        slope, _, _, pval, _ = linregress(sub["fiscal_year"], sub["sga_rev_median"])
        median_cr4 = sub["cr4"].median() if "cr4" in sub.columns else np.nan

        results.append({
            "sector": sector,
            "sga_rev_slope": round(slope, 6),
            "sga_rev_pvalue": round(pval, 4),
            "sga_rev_trend": "falling" if slope < 0 and pval < 0.1 else ("rising" if slope > 0 and pval < 0.1 else "stable"),
            "median_cr4": round(median_cr4, 3) if pd.notna(median_cr4) else np.nan,
            "sga_rev_2010": sub[sub["fiscal_year"] == 2010]["sga_rev_median"].iloc[0] if 2010 in sub["fiscal_year"].values else np.nan,
            "sga_rev_2024": sub[sub["fiscal_year"] == 2024]["sga_rev_median"].iloc[0] if 2024 in sub["fiscal_year"].values else np.nan,
            "n_years": len(sub),
        })

    out = pd.DataFrame(results).sort_values("sga_rev_slope")
    path = DATA_DIR / "H15_monopsony.csv"
    out.to_csv(path, index=False)
    print(f"Saved: {path} ({len(out):,} rows)")

    print(f"\n--- Monopsony Signals: Falling SGA/Revenue ---")
    for _, row in out.iterrows():
        cr4_str = f"CR4={row['median_cr4']:.2f}" if pd.notna(row["median_cr4"]) else "CR4=N/A"
        flag = " ← MONOPSONY?" if row["sga_rev_trend"] == "falling" and pd.notna(row["median_cr4"]) and row["median_cr4"] > 0.4 else ""
        print(f"  {row['sector']:30s}  Δ/yr={row['sga_rev_slope']:+.4f}  {row['sga_rev_trend']:7s}  {cr4_str}{flag}")


if __name__ == "__main__":
    run()
