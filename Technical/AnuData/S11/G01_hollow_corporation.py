#!/usr/bin/env python3
"""
G01: Hollow Corporation Analysis.

A "hollow corporation" returns more than 100% of FCF to shareholders
(buybacks + dividends > FCF). It's extracting, not investing.
"""

from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base.parquet"
FCF_FILE = Path(__file__).parent.parent / "S10" / "data" / "F01_firm_fcf.csv"
MIN_YEAR = 2008


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    df = df[df["fiscal_year"] >= MIN_YEAR].copy()
    print(f"Loaded {len(df):,} records")

    # Shareholder distributions
    shares = df["shares_out_bs"].fillna(df["shares_outstanding"])
    df["dividends_total"] = (df["dividends_per_share"].fillna(0) * shares).clip(lower=0)
    df["buybacks"] = df["buyback_amount"].fillna(0).abs()
    df["total_distribution"] = df["dividends_total"] + df["buybacks"]

    # FCF
    df["fcf"] = df["free_cash_flow"].fillna(
        df["operating_cash_flow"] - df["capital_expenditures"]
    )

    # Payout ratio
    df["payout_ratio"] = df["total_distribution"] / df["fcf"].where(df["fcf"] > 0)

    # Revenue growth
    df = df.sort_values(["cik", "fiscal_year"])
    df["rev_growth"] = df.groupby("cik")["revenue"].pct_change()

    # Debt change
    df["_total_debt"] = df["long_term_debt"].fillna(0) + df["current_liabilities"].fillna(0)
    df["debt_increasing"] = df.groupby("cik")["_total_debt"].diff() > 0

    # Hollow score (0-4)
    capex = df["capital_expenditures"].fillna(0).abs()
    dep = df["depreciation_amortization"].fillna(0).abs()
    df["hollow_score"] = (
        (df["payout_ratio"] > 1.0).astype(int) +
        (capex < dep).astype(int) +
        (df["rev_growth"] < 0).astype(int) +
        df["debt_increasing"].fillna(False).astype(int)
    )

    # Net extraction
    df["net_extraction"] = df["total_distribution"] - df["fcf"].clip(lower=0)

    # Firm-level output
    out_cols = ["cik", "fiscal_year", "sector", "fcf", "total_distribution",
                "buybacks", "dividends_total", "payout_ratio", "hollow_score", "net_extraction"]
    valid = df[out_cols].dropna(subset=["fcf"])
    p1 = DATA_DIR / "G01_firm_hollow.csv"
    valid.to_csv(p1, index=False)
    print(f"Saved: {p1} ({len(valid):,} rows)")

    # Sector aggregation
    valid_s = valid[valid["sector"] != "Unknown"]
    agg = valid_s.groupby(["sector", "fiscal_year"]).agg(
        pct_hollow=("payout_ratio", lambda x: (x > 1.0).mean()),
        pct_high_hollow=("hollow_score", lambda x: (x >= 3).mean()),
        net_extraction_bn=("net_extraction", lambda x: x.sum() / 1e9),
        total_distribution_bn=("total_distribution", lambda x: x.sum() / 1e9),
        total_fcf_bn=("fcf", lambda x: x.sum() / 1e9),
        n_firms=("cik", "nunique"),
    ).reset_index()

    p2 = DATA_DIR / "G01_hollow_corporation.csv"
    agg.to_csv(p2, index=False)
    print(f"Saved: {p2} ({len(agg):,} rows)")

    # Summary
    recent = agg[agg["fiscal_year"] >= 2020]
    if not recent.empty:
        print(f"\n--- Hollow Corporation (2020+) ---")
        summary = recent.groupby("sector").agg(
            hollow=("pct_hollow", "mean"),
            high_h=("pct_high_hollow", "mean"),
            extract=("net_extraction_bn", "sum"),
        ).sort_values("hollow", ascending=False)
        for sector, row in summary.iterrows():
            print(f"  {sector:30s}  Hollow={row['hollow']:.0%}  HiScore={row['high_h']:.0%}  "
                  f"NetExtract=${row['extract']:.1f}B")

    # Total extraction
    total = recent["net_extraction_bn"].sum()
    print(f"\n  Total net extraction (2020+): ${total:.1f}B")


if __name__ == "__main__":
    run()
