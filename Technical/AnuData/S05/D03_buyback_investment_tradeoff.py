#!/usr/bin/env python3
"""
D03: Buyback-Investment Tradeoff

Is there a firm-level tradeoff between buybacks and capital investment?
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base.parquet"


def analyze(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(subset=["total_assets"])
    df = df[df["total_assets"] > 0]

    has_buyback = "buyback_amount" in df.columns and df["buyback_amount"].notna().any()
    has_capex = df["capital_expenditures"].notna().any()
    if not has_buyback or not has_capex:
        print("  Missing buyback or capex data")
        return pd.DataFrame()

    df = df[df["buyback_amount"].notna() & df["capital_expenditures"].notna()].copy()
    df["buyback_intensity"] = df["buyback_amount"] / df["total_assets"]
    df["investment_rate"] = df["capital_expenditures"].abs() / df["total_assets"]
    df["ocf_ratio"] = df["operating_cash_flow"] / df["total_assets"]

    results = []
    for year, grp in df.groupby("fiscal_year"):
        if len(grp) < 50:
            continue

        grp = grp.copy()
        grp["buyback_q"] = pd.qcut(grp["buyback_intensity"].rank(method="first"), 4,
                                    labels=["Q1_low", "Q2", "Q3", "Q4_high"])

        corr = grp[["buyback_intensity", "investment_rate"]].corr().iloc[0, 1]

        for q, qgrp in grp.groupby("buyback_q", observed=True):
            results.append({
                "fiscal_year": year,
                "buyback_quartile": q,
                "n_firms": len(qgrp),
                "avg_buyback_intensity": qgrp["buyback_intensity"].mean(),
                "avg_investment_rate": qgrp["investment_rate"].mean(),
                "avg_ocf_ratio": qgrp["ocf_ratio"].mean(),
                "correlation": corr,
            })

    return pd.DataFrame(results)


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    result = analyze(df)

    if result.empty:
        print("No results — data insufficient")
        return

    out = DATA_DIR / "D03_buyback_investment.csv"
    result.to_csv(out, index=False)
    print(f"Saved: {out} ({len(result):,} rows)")

    print(f"\n--- D03: Buyback-Investment Tradeoff ---")
    recent = result[result["fiscal_year"] >= 2018]
    if not recent.empty:
        print(f"  Correlation (buyback vs investment, 2018+): {recent['correlation'].mean():.3f}")
        for q in ["Q1_low", "Q4_high"]:
            qdata = recent[recent["buyback_quartile"] == q]
            if not qdata.empty:
                print(f"  {q} buyback: investment rate={qdata['avg_investment_rate'].mean():.4f}, "
                      f"OCF={qdata['avg_ocf_ratio'].mean():.4f}")


if __name__ == "__main__":
    run()
