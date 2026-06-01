#!/usr/bin/env python3
"""D17: Debt-Funded Buybacks — are firms borrowing to buy back stock?"""
from pathlib import Path
import numpy as np, pandas as pd

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base.parquet"

def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    if "buyback_amount" not in df.columns:
        print("No buyback data"); return
    df = df.dropna(subset=["buyback_amount", "long_term_debt"])
    df = df.sort_values(["cik", "fiscal_year"])
    df["debt_change"] = df.groupby("cik")["long_term_debt"].diff()
    df = df.dropna(subset=["debt_change"])
    results = []
    for year, grp in df.groupby("fiscal_year"):
        has_buyback = grp[grp["buyback_amount"] > 0]
        debt_and_buyback = has_buyback[has_buyback["debt_change"] > 0]
        total_buybacks = has_buyback["buyback_amount"].sum()
        debt_funded = debt_and_buyback[["buyback_amount", "debt_change"]].min(axis=1).sum()
        results.append({"fiscal_year": year, "n_buyback_firms": len(has_buyback),
                        "n_debt_and_buyback": len(debt_and_buyback),
                        "total_buybacks_bn": total_buybacks / 1e9,
                        "debt_funded_bn": debt_funded / 1e9,
                        "share_debt_funded": debt_funded / total_buybacks if total_buybacks > 0 else 0,
                        "pct_firms_debt_buyback": len(debt_and_buyback) / len(has_buyback) if len(has_buyback) > 0 else 0})
    result = pd.DataFrame(results)
    out = DATA_DIR / "D17_debt_funded_buybacks.csv"
    result.to_csv(out, index=False)
    print(f"Saved: {out} ({len(result)} years)")
    print(f"\n--- D17: Debt-Funded Buybacks ---")
    for s, e in [(2010, 2014), (2015, 2019), (2020, 2025)]:
        dec = result[(result["fiscal_year"] >= s) & (result["fiscal_year"] <= e)]
        if not dec.empty:
            print(f"  {s}-{e}: {dec['share_debt_funded'].mean():.1%} of buybacks debt-funded, "
                  f"{dec['pct_firms_debt_buyback'].mean():.1%} of firms")

if __name__ == "__main__": run()
