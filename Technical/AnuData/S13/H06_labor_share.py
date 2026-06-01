#!/usr/bin/env python3
"""
H06: Implied Labor Share from SGA.

Labor share = SGA / (SGA + operating_income) — fraction of value added
going to workers (approximation).
"""

from pathlib import Path
import numpy as np, pandas as pd

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base.parquet"
MIN_YEAR = 2008

def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    df = df[(df["fiscal_year"] >= MIN_YEAR) & (df["sector"] != "Unknown")].copy()
    df = df.dropna(subset=["sga_expense", "operating_income"])
    print(f"Loaded {len(df):,} records")

    va = df["sga_expense"] + df["operating_income"]
    df["labor_share"] = df["sga_expense"] / va.where(va > 0)
    df["sga_revenue"] = df["sga_expense"] / df["revenue"].where(df["revenue"] > 0)
    df["rev_per_sga"] = df["revenue"] / df["sga_expense"].where(df["sga_expense"] > 0)

    for col in ["labor_share", "sga_revenue"]:
        lo, hi = df[col].quantile(0.01), df[col].quantile(0.99)
        df[col] = df[col].clip(lo, hi)

    out = df[["cik","fiscal_year","sector","labor_share","sga_revenue","rev_per_sga"]].dropna(subset=["labor_share"])
    out.to_csv(DATA_DIR / "H06_firm_labor.csv", index=False)

    agg = df.groupby(["sector","fiscal_year"]).agg(
        labor_share=("labor_share","median"), sga_revenue=("sga_revenue","median"),
        n=("cik","nunique")).reset_index()
    agg.to_csv(DATA_DIR / "H06_labor_share.csv", index=False)
    print(f"Saved H06 ({len(out):,} firm rows, {len(agg):,} agg rows)")

    # Trend
    early = agg[(agg["fiscal_year"]>=2010)&(agg["fiscal_year"]<=2014)]
    recent = agg[agg["fiscal_year"]>=2020]
    if not early.empty and not recent.empty:
        e_ls = early["labor_share"].median()
        r_ls = recent["labor_share"].median()
        print(f"\n--- Labor Share Trend ---")
        print(f"  2010-14: {e_ls:.1%}")
        print(f"  2020+:   {r_ls:.1%}  Δ={r_ls-e_ls:+.1%}")
        if r_ls < e_ls:
            print(f"  Labor share FALLING — consistent with capital deepening / extraction")

    print(f"\n--- Sector Labor Share (2020+) ---")
    for sector, ls in recent.groupby("sector")["labor_share"].median().sort_values(ascending=False).items():
        print(f"  {sector:30s}  {ls:.0%}")

if __name__ == "__main__":
    run()
