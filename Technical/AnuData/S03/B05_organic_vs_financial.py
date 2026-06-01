#!/usr/bin/env python3
"""
B05: Organic vs Financial Growth

Are firms growing through production or financial engineering?
Operating cash flow vs financing cash flow as share of revenue.
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base.parquet"


def analyze(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(subset=["operating_cash_flow", "revenue"])
    df = df[df["revenue"] > 0]

    results = []
    for (sector, year), grp in df.groupby(["sector", "fiscal_year"]):
        if len(grp) < 5:
            continue
        rev = grp["revenue"].sum()
        row = {
            "sector": sector,
            "fiscal_year": year,
            "n_firms": grp["cik"].nunique(),
            "ocf_to_revenue": grp["operating_cash_flow"].sum() / rev,
        }
        if grp["investing_cash_flow"].notna().any():
            row["icf_to_revenue"] = grp["investing_cash_flow"].sum() / rev
        if grp["financing_cash_flow"].notna().any():
            row["fcf_to_revenue"] = grp["financing_cash_flow"].sum() / rev
        if grp["free_cash_flow"].notna().any():
            row["free_cf_to_revenue"] = grp["free_cash_flow"].sum() / rev
        results.append(row)

    return pd.DataFrame(results)


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    result = analyze(df)

    out = DATA_DIR / "B05_organic_vs_financial.csv"
    result.to_csv(out, index=False)
    print(f"Saved: {out} ({len(result):,} rows)")

    print(f"\n--- B05: Organic vs Financial Growth ---")
    agg = result.groupby("fiscal_year").agg(
        ocf=("ocf_to_revenue", "mean"),
        fcf=("fcf_to_revenue", "mean"),
    )
    for s, e in [(2000, 2009), (2010, 2019), (2020, 2025)]:
        dec = agg.loc[s:e]
        if not dec.empty:
            print(f"  {s}-{e}: OCF/Rev={dec['ocf'].mean():.3f}, "
                  f"FinCF/Rev={dec.get('fcf', pd.Series()).mean():.3f}")


if __name__ == "__main__":
    run()
