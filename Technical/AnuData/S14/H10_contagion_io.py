#!/usr/bin/env python3
"""
H10: Sectoral Contagion — revenue correlation as dependency proxy.

Since BEA IO tables don't map cleanly to our 15-sector classification,
we approximate inter-sector dependency via revenue growth correlations.
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base.parquet"
MIN_YEAR = 2008


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    df = df[(df["fiscal_year"] >= MIN_YEAR) & (df["sector"] != "Unknown")].copy()
    print(f"Loaded {len(df):,} records")

    # Sector-level revenue growth per year
    sector_yr = df.groupby(["sector", "fiscal_year"]).agg(
        total_rev=("revenue", "sum"),
        zombie_share=("operating_income", lambda x: (x < df.loc[x.index, "interest_expense"].fillna(0)).mean()),
    ).reset_index()
    sector_yr = sector_yr.sort_values(["sector", "fiscal_year"])
    sector_yr["rev_growth"] = sector_yr.groupby("sector")["total_rev"].pct_change()

    # Revenue growth correlation matrix across sectors
    pivot = sector_yr.pivot(index="fiscal_year", columns="sector", values="rev_growth").dropna(how="all")
    corr = pivot.corr()

    # Save correlation matrix
    p1 = DATA_DIR / "H10_sector_correlation.csv"
    corr.to_csv(p1)
    print(f"Saved: {p1}")

    # Identify most correlated sector pairs (dependencies)
    pairs = []
    for i, s1 in enumerate(corr.columns):
        for j, s2 in enumerate(corr.columns):
            if i < j:
                pairs.append({"sector_1": s1, "sector_2": s2, "correlation": corr.loc[s1, s2]})
    pairs_df = pd.DataFrame(pairs).sort_values("correlation", ascending=False)

    p2 = DATA_DIR / "H10_contagion.csv"
    pairs_df.to_csv(p2, index=False)
    print(f"Saved: {p2} ({len(pairs_df):,} pairs)")

    # Systemically important sectors: which sector's zombie crisis would cascade most?
    zombie_by_sector = sector_yr[sector_yr["fiscal_year"] >= 2020].groupby("sector")["zombie_share"].median()
    avg_corr = corr.abs().mean()

    systemic = pd.DataFrame({
        "zombie_share": zombie_by_sector,
        "avg_correlation": avg_corr,
        "systemic_risk": zombie_by_sector * avg_corr,
    }).sort_values("systemic_risk", ascending=False)

    p3 = DATA_DIR / "H10_systemic_risk.csv"
    systemic.to_csv(p3)
    print(f"Saved: {p3}")

    print(f"\n--- Strongest Inter-Sector Dependencies ---")
    for _, row in pairs_df.head(10).iterrows():
        print(f"  {row['sector_1']:25s} ↔ {row['sector_2']:25s}  r={row['correlation']:.3f}")

    print(f"\n--- Systemic Risk (zombie × correlation) ---")
    for sector, row in systemic.head(8).iterrows():
        print(f"  {sector:30s}  Zombie={row['zombie_share']:.0%}  AvgCorr={row['avg_correlation']:.2f}  "
              f"Risk={row['systemic_risk']:.3f}")


if __name__ == "__main__":
    run()
