#!/usr/bin/env python3
"""
A07: Revenue Growth vs Margin Expansion

Decomposes profit growth into revenue growth and margin change.
ΔProfit ≈ ΔRevenue × Margin + Revenue × ΔMargin
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base.parquet"


def analyze(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(subset=["revenue", "operating_income"])
    df = df[df["revenue"] > 0]

    sector_year = df.groupby(["sector", "fiscal_year"]).agg(
        total_revenue=("revenue", "sum"),
        total_oi=("operating_income", "sum"),
        n_firms=("cik", "nunique"),
    ).reset_index()
    sector_year["operating_margin"] = sector_year["total_oi"] / sector_year["total_revenue"]

    results = []
    for sector, grp in sector_year.groupby("sector"):
        grp = grp.sort_values("fiscal_year")
        for i in range(1, len(grp)):
            curr = grp.iloc[i]
            prev = grp.iloc[i - 1]
            if prev["total_revenue"] <= 0:
                continue

            d_rev = curr["total_revenue"] - prev["total_revenue"]
            d_margin = curr["operating_margin"] - prev["operating_margin"]
            d_profit = curr["total_oi"] - prev["total_oi"]

            # Decomposition: ΔP = ΔR × M_prev + R_prev × ΔM + ΔR × ΔM
            revenue_effect = d_rev * prev["operating_margin"]
            margin_effect = prev["total_revenue"] * d_margin
            interaction = d_rev * d_margin

            results.append({
                "sector": sector,
                "fiscal_year": curr["fiscal_year"],
                "revenue_growth": d_rev / prev["total_revenue"],
                "margin_change": d_margin,
                "profit_change": d_profit / prev["total_oi"] if prev["total_oi"] != 0 else np.nan,
                "revenue_effect": revenue_effect,
                "margin_effect": margin_effect,
                "interaction_effect": interaction,
                "revenue_share_of_growth": revenue_effect / d_profit if d_profit != 0 else np.nan,
            })

    return pd.DataFrame(results)


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    result = analyze(df)

    out = DATA_DIR / "A07_growth_decomposition.csv"
    result.to_csv(out, index=False)
    print(f"Saved: {out} ({len(result):,} rows)")

    print(f"\n--- A07: Growth Decomposition ---")
    decades = [(2000, 2009), (2010, 2019), (2020, 2025)]
    for s, e in decades:
        dec = result[(result["fiscal_year"] >= s) & (result["fiscal_year"] <= e)]
        if not dec.empty:
            rev_share = dec["revenue_share_of_growth"].dropna()
            rev_share = rev_share[(rev_share > -5) & (rev_share < 5)]
            print(f"  {s}-{e}: Revenue share of profit growth={rev_share.mean():.2f}, "
                  f"Avg revenue growth={dec['revenue_growth'].mean():.3f}, "
                  f"Avg margin change={dec['margin_change'].mean():.4f}")


if __name__ == "__main__":
    run()
