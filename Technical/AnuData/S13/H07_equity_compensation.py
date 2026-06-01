#!/usr/bin/env python3
"""
H07: Stock-Based Compensation as Hidden Dilution.

Stock comp inflates earnings (non-cash expense add-back) while diluting
shareholders. Tests whether this explains earnings obscurance.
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

    # Equity comp ratio
    df["equity_comp_ratio"] = df["stock_comp"] / df["sga_expense"].where(df["sga_expense"] > 0)

    # Share dilution
    df = df.sort_values(["cik", "fiscal_year"])
    shares = df["shares_out_bs"].fillna(df["shares_outstanding"])
    df["share_change"] = df.groupby("cik")[shares.name if hasattr(shares, 'name') else "shares_out_bs"].pct_change()

    # Cash-adjusted earnings (subtract stock comp as if it were cash)
    df["ni_cash_adjusted"] = df["net_income"] - df["stock_comp"].fillna(0)

    # Cash conversion with adjustment
    df["cc_reported"] = df["operating_cash_flow"] / df["net_income"].where(df["net_income"].abs() > 0)
    df["cc_adjusted"] = df["operating_cash_flow"] / df["ni_cash_adjusted"].where(df["ni_cash_adjusted"].abs() > 0)

    # Stock comp as % of net income
    df["sbc_pct_ni"] = df["stock_comp"] / df["net_income"].where(df["net_income"] > 0)

    for col in ["equity_comp_ratio", "sbc_pct_ni", "cc_reported", "cc_adjusted"]:
        lo, hi = df[col].quantile(0.01), df[col].quantile(0.99)
        df[col] = df[col].clip(lo, hi)

    # Firm output
    out_cols = ["cik", "fiscal_year", "sector", "stock_comp", "equity_comp_ratio",
                "sbc_pct_ni", "cc_reported", "cc_adjusted", "share_change"]
    p1 = DATA_DIR / "H07_firm_comp.csv"
    df[out_cols].dropna(subset=["stock_comp"]).to_csv(p1, index=False)
    print(f"Saved: {p1}")

    # Sector aggregation
    agg = df.groupby(["sector", "fiscal_year"]).agg(
        equity_comp_ratio=("equity_comp_ratio", "median"),
        sbc_pct_ni=("sbc_pct_ni", "median"),
        cc_reported=("cc_reported", "median"),
        cc_adjusted=("cc_adjusted", "median"),
        total_sbc_bn=("stock_comp", lambda x: x.sum() / 1e9),
        n_firms=("cik", "nunique"),
    ).reset_index()

    p2 = DATA_DIR / "H07_equity_comp.csv"
    agg.to_csv(p2, index=False)
    print(f"Saved: {p2} ({len(agg):,} rows)")

    recent = agg[agg["fiscal_year"] >= 2020]
    if not recent.empty:
        print(f"\n--- Equity Compensation (2020+) ---")
        summary = recent.groupby("sector").agg(
            ecr=("equity_comp_ratio", "median"),
            sbc_ni=("sbc_pct_ni", "median"),
            cc_r=("cc_reported", "median"),
            cc_a=("cc_adjusted", "median"),
        ).sort_values("ecr", ascending=False)
        for sector, row in summary.iterrows():
            gap = row["cc_r"] - row["cc_a"]
            print(f"  {sector:30s}  SBC/SGA={row['ecr']:.0%}  SBC/NI={row['sbc_ni']:.0%}  "
                  f"CC={row['cc_r']:.2f}→{row['cc_a']:.2f} (Δ={gap:+.2f})")


if __name__ == "__main__":
    run()
