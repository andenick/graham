#!/usr/bin/env python3
"""
A02: Secular Profit Rate Trend

Is there a falling rate of profit across US corporations?
Computes aggregate ROA, ROE, and operating profit rate by year.
Decomposes by financial vs non-financial, size quartile.
Compares with BEA corporate profits from FRED.
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base.parquet"

FINANCIAL_SECTORS = {"Financials", "Financial Services"}


def analyze(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(subset=["net_income", "total_assets"])
    df = df[df["total_assets"] > 0]
    df["is_financial"] = df["sector"].isin(FINANCIAL_SECTORS)

    results = []
    for year, grp in df.groupby("fiscal_year"):
        row = {"fiscal_year": year, "n_firms": grp["cik"].nunique()}

        # Aggregate rates (asset-weighted)
        row["roa"] = grp["net_income"].sum() / grp["total_assets"].sum()
        has_eq = grp["stockholders_equity"].notna() & (grp["stockholders_equity"] > 0)
        if has_eq.any():
            eq_grp = grp[has_eq]
            row["roe"] = eq_grp["net_income"].sum() / eq_grp["stockholders_equity"].sum()
        has_oi = grp["operating_income"].notna()
        if has_oi.any():
            row["operating_rate"] = grp.loc[has_oi, "operating_income"].sum() / grp.loc[has_oi, "total_assets"].sum()

        # Financial vs non-financial
        for label, mask in [("nonfin", ~grp["is_financial"]), ("fin", grp["is_financial"])]:
            sub = grp[mask]
            if len(sub) > 10 and sub["total_assets"].sum() > 0:
                row[f"roa_{label}"] = sub["net_income"].sum() / sub["total_assets"].sum()
                row[f"n_{label}"] = sub["cik"].nunique()

        # Size quartile decomposition (by total_assets)
        grp = grp.copy()
        try:
            grp["size_q"] = pd.qcut(grp["total_assets"].rank(method="first"), 4,
                                     labels=["Q1_small", "Q2", "Q3", "Q4_large"])
            for q, qgrp in grp.groupby("size_q", observed=True):
                if qgrp["total_assets"].sum() > 0:
                    row[f"roa_{q}"] = qgrp["net_income"].sum() / qgrp["total_assets"].sum()
        except (ValueError, IndexError):
            pass

        # FRED comparison
        if "bea_corporate_profits_bn" in grp.columns:
            row["bea_profits_bn"] = grp["bea_corporate_profits_bn"].iloc[0]
        if "gdp_deflator" in grp.columns:
            row["gdp_deflator"] = grp["gdp_deflator"].iloc[0]

        results.append(row)

    return pd.DataFrame(results)


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print("Loading panel ...")
    df = pd.read_parquet(BASE)

    result = analyze(df)

    out = DATA_DIR / "A02_secular_profit_rate.csv"
    result.to_csv(out, index=False)
    print(f"Saved: {out} ({len(result)} years)")

    print(f"\n--- A02: Secular Profit Rate ---")
    decades = [(1990, 1999), (2000, 2009), (2010, 2019), (2020, 2025)]
    for start, end in decades:
        dec = result[(result["fiscal_year"] >= start) & (result["fiscal_year"] <= end)]
        if not dec.empty:
            print(f"  {start}-{end}: ROA={dec['roa'].mean():.4f}, "
                  f"ROE={dec.get('roe', pd.Series()).mean():.4f}, "
                  f"n={dec['n_firms'].mean():.0f}")

    if "roa_nonfin" in result.columns and "roa_fin" in result.columns:
        recent = result[result["fiscal_year"] >= 2020]
        if not recent.empty:
            print(f"\n  Recent (2020+): Non-fin ROA={recent['roa_nonfin'].mean():.4f}, "
                  f"Fin ROA={recent['roa_fin'].mean():.4f}")


if __name__ == "__main__":
    run()
