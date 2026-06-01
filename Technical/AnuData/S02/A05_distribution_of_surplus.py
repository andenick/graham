#!/usr/bin/env python3
"""
A05: Distribution of Corporate Surplus

Payout ratios (dividends + buybacks vs retention) over time by sector.
Tracks the shift from retention-led to distribution-led corporate behavior.
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base.parquet"


def analyze(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(subset=["net_income"])
    df = df[df["net_income"] > 0]

    has_div = df["dividends_per_share"].notna() & df["shares_out_bs"].notna()
    df.loc[has_div, "total_dividends"] = (
        df.loc[has_div, "dividends_per_share"] * df.loc[has_div, "shares_out_bs"]
    )

    results = []
    for year, grp in df.groupby("fiscal_year"):
        ni = grp["net_income"].sum()
        div = grp["total_dividends"].sum() if "total_dividends" in grp.columns else 0
        buyback = grp["buyback_amount"].sum() if "buyback_amount" in grp.columns and grp["buyback_amount"].notna().any() else 0

        row = {
            "fiscal_year": year,
            "n_firms": grp["cik"].nunique(),
            "total_net_income": ni,
            "total_dividends": div,
            "total_buybacks": buyback,
            "total_distribution": div + buyback,
            "payout_ratio": div / ni if ni > 0 else np.nan,
            "buyback_ratio": buyback / ni if ni > 0 else np.nan,
            "total_distribution_ratio": (div + buyback) / ni if ni > 0 else np.nan,
            "retention_ratio": 1 - (div + buyback) / ni if ni > 0 else np.nan,
        }

        if "capital_expenditures" in grp.columns:
            capex = grp["capital_expenditures"].sum()
            row["total_capex"] = capex
            row["distribution_vs_capex"] = (div + buyback) / capex if capex > 0 else np.nan

        results.append(row)

    return pd.DataFrame(results)


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    result = analyze(df)

    out = DATA_DIR / "A05_distribution_of_surplus.csv"
    result.to_csv(out, index=False)
    print(f"Saved: {out} ({len(result)} years)")

    print(f"\n--- A05: Distribution of Surplus ---")
    decades = [(2000, 2009), (2010, 2019), (2020, 2025)]
    for s, e in decades:
        dec = result[(result["fiscal_year"] >= s) & (result["fiscal_year"] <= e)]
        if not dec.empty:
            print(f"  {s}-{e}: Payout={dec['payout_ratio'].mean():.3f}, "
                  f"Buyback={dec['buyback_ratio'].mean():.3f}, "
                  f"Total dist={dec['total_distribution_ratio'].mean():.3f}")


if __name__ == "__main__":
    run()
