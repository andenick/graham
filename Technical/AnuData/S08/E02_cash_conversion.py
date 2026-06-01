#!/usr/bin/env python3
"""
E02: Cash Conversion Cycle — DSO + DIO - DPO.

Measures working capital efficiency: how many days between paying suppliers
and collecting from customers.
"""

from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base.parquet"


def compute_ccc(df: pd.DataFrame) -> pd.DataFrame:
    df = df[df["sector"] != "Unknown"].copy()
    df = df.dropna(subset=["revenue"])
    df = df[df["revenue"] > 0]

    cogs = df["cost_of_revenue"].fillna(df["revenue"] * 0.7)  # fallback for missing COGS

    df["dso"] = (df["accounts_receivable"] / df["revenue"]) * 365
    df["dio"] = (df["inventory"] / cogs) * 365
    df["dpo"] = (df["accounts_payable"] / cogs) * 365
    df["ccc"] = df["dso"] + df["dio"] - df["dpo"]

    for col in ["dso", "dio", "dpo", "ccc"]:
        lo, hi = df[col].quantile(0.01), df[col].quantile(0.99)
        df[col] = df[col].clip(lo, hi)

    agg = df.groupby(["sector", "fiscal_year"]).agg(
        dso=("dso", "median"),
        dio=("dio", "median"),
        dpo=("dpo", "median"),
        ccc=("ccc", "median"),
        n_firms=("cik", "nunique"),
    ).reset_index()

    return agg


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    print(f"Loaded {len(df):,} records")

    result = compute_ccc(df)
    path = DATA_DIR / "E02_cash_conversion.csv"
    result.to_csv(path, index=False)
    print(f"Saved: {path} ({len(result):,} rows)")

    recent = result[result["fiscal_year"] >= 2020]
    if not recent.empty:
        print(f"\n--- Cash Conversion Cycle (2020+, median days) ---")
        summary = recent.groupby("sector")[["dso", "dio", "dpo", "ccc"]].median()
        summary = summary.sort_values("ccc", ascending=False)
        for sector, row in summary.iterrows():
            print(f"  {sector:30s}  DSO={row['dso']:5.1f}  DIO={row['dio']:5.1f}  DPO={row['dpo']:5.1f}  CCC={row['ccc']:+6.1f}")


if __name__ == "__main__":
    run()
