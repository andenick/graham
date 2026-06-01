#!/usr/bin/env python3
"""
C07: Labor Cost Proxy & Productivity

SGA/revenue as labor share proxy. Stock comp as share of SGA.
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base.parquet"


def analyze(df: pd.DataFrame) -> pd.DataFrame:
    has_sga = df["sga_expense"].notna() if "sga_expense" in df.columns else pd.Series(False, index=df.index)
    df = df[has_sga & df["revenue"].notna() & (df["revenue"] > 0)].copy()

    df["sga_intensity"] = df["sga_expense"] / df["revenue"]

    results = []
    for (sector, year), grp in df.groupby(["sector", "fiscal_year"]):
        if len(grp) < 5:
            continue
        rev = grp["revenue"].sum()
        row = {
            "sector": sector,
            "fiscal_year": year,
            "n_firms": grp["cik"].nunique(),
            "sga_intensity_agg": grp["sga_expense"].sum() / rev,
            "sga_intensity_median": grp["sga_intensity"].median(),
        }

        if "stock_comp" in grp.columns and grp["stock_comp"].notna().any():
            sga_total = grp["sga_expense"].sum()
            sc_total = grp["stock_comp"].sum()
            row["stock_comp_pct_sga"] = sc_total / sga_total if sga_total > 0 else np.nan

        if "cost_of_revenue" in grp.columns and grp["cost_of_revenue"].notna().any():
            cogs = grp["cost_of_revenue"].sum()
            row["cogs_to_revenue"] = cogs / rev if rev > 0 else np.nan
            row["sga_plus_cogs_to_revenue"] = (grp["sga_expense"].sum() + cogs) / rev

        results.append(row)

    return pd.DataFrame(results)


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    result = analyze(df)

    out = DATA_DIR / "C07_labor_proxy.csv"
    result.to_csv(out, index=False)
    print(f"Saved: {out} ({len(result):,} rows)")

    print(f"\n--- C07: Labor Proxy ---")
    if not result.empty:
        recent = result[result["fiscal_year"] >= 2020]
        top = recent.groupby("sector")["sga_intensity_agg"].mean().sort_values(ascending=False).head(8)
        print("  SGA/Revenue by sector (2020+):")
        for sector, val in top.items():
            print(f"    {sector:30s} {val:.3f}")


if __name__ == "__main__":
    run()
