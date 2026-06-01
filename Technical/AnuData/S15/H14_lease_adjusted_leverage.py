#!/usr/bin/env python3
"""
H14: Lease-Adjusted Leverage — Hidden Debt in Operating Leases (ASC 842).
"""

from pathlib import Path
import numpy as np, pandas as pd

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base.parquet"
MIN_YEAR = 2017

def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    df = df[(df["fiscal_year"] >= MIN_YEAR) & (df["sector"] != "Unknown")].copy()
    df = df.dropna(subset=["total_liabilities", "stockholders_equity"])
    df = df[df["stockholders_equity"].abs() > 0]
    print(f"Loaded {len(df):,} records")

    df["de_standard"] = df["total_liabilities"] / df["stockholders_equity"]
    df["lease_adj_debt"] = df["total_liabilities"] + df["lease_rou_asset"].fillna(0)
    df["de_lease_adj"] = df["lease_adj_debt"] / df["stockholders_equity"]
    df["leverage_increase"] = (df["de_lease_adj"] - df["de_standard"]) / df["de_standard"].where(df["de_standard"] > 0)
    df["has_lease"] = df["lease_rou_asset"].notna() & (df["lease_rou_asset"] > 0)

    # ICR adjustment
    ie = df["interest_expense"].fillna(0)
    oi = df["operating_income"].fillna(0)
    df["icr_standard"] = oi / ie.where(ie > 0)
    df["zombie_standard"] = (oi < ie) & (ie > 0)

    for col in ["de_standard","de_lease_adj","leverage_increase"]:
        lo, hi = df[col].quantile(0.01), df[col].quantile(0.99)
        df[col] = df[col].clip(lo, hi)

    agg = df.groupby(["sector","fiscal_year"]).agg(
        de_standard=("de_standard","median"), de_lease_adj=("de_lease_adj","median"),
        leverage_increase=("leverage_increase","median"), pct_with_lease=("has_lease","mean"),
        n=("cik","nunique")).reset_index()
    path = DATA_DIR / "H14_lease_leverage.csv"
    agg.to_csv(path, index=False)
    print(f"Saved: {path} ({len(agg):,} rows)")

    recent = agg[(agg["fiscal_year"]>=2020) & (agg["pct_with_lease"]>0.1)]
    if not recent.empty:
        print(f"\n--- Lease-Adjusted Leverage (2020+) ---")
        summary = recent.groupby("sector").agg(
            de_s=("de_standard","median"), de_l=("de_lease_adj","median"),
            li=("leverage_increase","median"), pl=("pct_with_lease","mean")).sort_values("li",ascending=False)
        for sector, row in summary.iterrows():
            print(f"  {sector:30s}  D/E={row['de_s']:.2f}→{row['de_l']:.2f}  "
                  f"Increase={row['li']:+.0%}  HasLease={row['pl']:.0%}")

if __name__ == "__main__":
    run()
