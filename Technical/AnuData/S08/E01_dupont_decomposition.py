#!/usr/bin/env python3
"""
E01: DuPont Decomposition — ROE = Margin × Turnover × Leverage.

Decomposes ROE into its three drivers by sector and year to identify
what's behind profitability changes over time.
"""

from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base.parquet"


def decompose(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(subset=["net_income", "revenue", "total_assets", "stockholders_equity"])
    df = df[(df["revenue"] > 0) & (df["total_assets"] > 0) & (df["stockholders_equity"].abs() > 0)]
    df = df[df["sector"] != "Unknown"]

    df["margin"] = df["net_income"] / df["revenue"]
    df["turnover"] = df["revenue"] / df["total_assets"]
    df["leverage"] = df["total_assets"] / df["stockholders_equity"]
    df["roe_dupont"] = df["margin"] * df["turnover"] * df["leverage"]

    # Winsorize extremes
    for col in ["margin", "turnover", "leverage", "roe_dupont"]:
        lo, hi = df[col].quantile(0.01), df[col].quantile(0.99)
        df[col] = df[col].clip(lo, hi)

    agg = df.groupby(["sector", "fiscal_year"]).agg(
        margin=("margin", "median"),
        turnover=("turnover", "median"),
        leverage=("leverage", "median"),
        roe_dupont=("roe_dupont", "median"),
        n_firms=("cik", "nunique"),
    ).reset_index()

    return agg


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    print(f"Loaded {len(df):,} records")

    result = decompose(df)
    path = DATA_DIR / "E01_dupont.csv"
    result.to_csv(path, index=False)
    print(f"Saved: {path} ({len(result):,} rows)")

    recent = result[result["fiscal_year"] >= 2020]
    if not recent.empty:
        print(f"\n--- DuPont Decomposition (2020+, median) ---")
        summary = recent.groupby("sector")[["margin", "turnover", "leverage", "roe_dupont"]].median()
        summary = summary.sort_values("roe_dupont", ascending=False)
        for sector, row in summary.iterrows():
            print(f"  {sector:30s}  M={row['margin']:+.3f}  T={row['turnover']:.3f}  L={row['leverage']:.2f}  ROE={row['roe_dupont']:+.3f}")


if __name__ == "__main__":
    run()
