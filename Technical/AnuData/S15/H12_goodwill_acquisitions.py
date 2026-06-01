#!/usr/bin/env python3
"""
H12: Growth by Acquisition vs Organic — Goodwill as M&A proxy.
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
    df = df.dropna(subset=["total_assets"])
    df = df[df["total_assets"] > 0]
    print(f"Loaded {len(df):,} records")

    df["gw_intensity"] = df["goodwill"].fillna(0) / df["total_assets"]
    df = df.sort_values(["cik", "fiscal_year"])
    df["gw_accretion"] = df.groupby("cik")["goodwill"].diff().fillna(0) / df["total_assets"]
    df["rev_growth"] = df.groupby("cik")["revenue"].pct_change()
    df["impairment_rate"] = df["impairment_charges"].fillna(0) / df["total_assets"]

    for col in ["gw_intensity", "gw_accretion", "impairment_rate"]:
        lo, hi = df[col].quantile(0.01), df[col].quantile(0.99)
        df[col] = df[col].clip(lo, hi)

    out = df[["cik","fiscal_year","sector","gw_intensity","gw_accretion","rev_growth","impairment_rate"]].dropna(subset=["gw_intensity"])
    out.to_csv(DATA_DIR / "H12_firm_goodwill.csv", index=False)
    agg = df.groupby(["sector","fiscal_year"]).agg(gw_intensity=("gw_intensity","median"),gw_accretion=("gw_accretion","median"),impairment_rate=("impairment_rate","median"),n=("cik","nunique")).reset_index()
    agg.to_csv(DATA_DIR / "H12_goodwill.csv", index=False)
    print(f"Saved H12 ({len(out):,} firm rows, {len(agg):,} agg rows)")

    recent = agg[agg["fiscal_year"]>=2020]
    if not recent.empty:
        print(f"\n--- Goodwill Intensity (2020+) ---")
        for sector, row in recent.groupby("sector")["gw_intensity"].median().sort_values(ascending=False).items():
            print(f"  {sector:30s}  GW/TA={row:.1%}")

if __name__ == "__main__":
    run()
