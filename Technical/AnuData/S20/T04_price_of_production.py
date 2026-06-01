#!/usr/bin/env python3
"""
T04: Shaikh's Regulating Capital — profit rates equalize to the rate
earned by the most efficient producers, not the average.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base.parquet"
MIN_YEAR = 2008


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    df = df[(df["fiscal_year"] >= MIN_YEAR) & (df["sector"] != "Unknown")].copy()
    df = df.dropna(subset=["operating_income", "total_assets", "revenue"])
    df = df[(df["total_assets"] > 0) & (df["revenue"] > 0)]
    print(f"Loaded {len(df):,} records")

    df["profit_rate"] = df["operating_income"] / df["total_assets"]
    df["capital_intensity"] = df["total_assets"] / df["revenue"]

    results = []
    for (sector, year), grp in df.groupby(["sector", "fiscal_year"]):
        if len(grp) < 20:
            continue

        # General (average) rate
        avg_rate = grp["operating_income"].sum() / grp["total_assets"].sum()

        # Regulating capital: top quartile of capital intensity with positive profits
        profitable = grp[grp["operating_income"] > 0]
        if len(profitable) < 5:
            continue
        ci_q75 = profitable["capital_intensity"].quantile(0.75)
        regulating = profitable[profitable["capital_intensity"] >= ci_q75]
        if len(regulating) < 3:
            continue
        reg_rate = regulating["operating_income"].sum() / regulating["total_assets"].sum()

        results.append({
            "sector": sector, "fiscal_year": year,
            "avg_rate": avg_rate, "reg_rate": reg_rate,
            "avg_std": grp["profit_rate"].std(),
            "reg_std": regulating["profit_rate"].std(),
            "n_firms": len(grp), "n_regulating": len(regulating),
        })

    out = pd.DataFrame(results)
    path = DATA_DIR / "T04_regulating_capital.csv"
    out.to_csv(path, index=False)
    print(f"Saved: {path} ({len(out):,} rows)")

    # Test: is the regulating rate more stable than the average rate?
    print(f"\n--- Regulating Capital vs Average Rate ---")
    agg = out.groupby("sector").agg(
        avg_rate_mean=("avg_rate", "mean"), avg_rate_std=("avg_rate", "std"),
        reg_rate_mean=("reg_rate", "mean"), reg_rate_std=("reg_rate", "std"),
    ).sort_values("reg_rate_mean", ascending=False)

    more_stable = 0
    for sector, row in agg.iterrows():
        stable = "MORE STABLE" if row["reg_rate_std"] < row["avg_rate_std"] else "less stable"
        if row["reg_rate_std"] < row["avg_rate_std"]:
            more_stable += 1
        print(f"  {sector:30s}  Avg={row['avg_rate_mean']:+.4f} (sd={row['avg_rate_std']:.4f})  "
              f"Reg={row['reg_rate_mean']:+.4f} (sd={row['reg_rate_std']:.4f})  {stable}")

    print(f"\n  {more_stable}/{len(agg)} sectors: regulating rate MORE stable than average")
    if more_stable > len(agg) / 2:
        print(f"  SHAIKH CONFIRMED: Regulating capital provides a more stable attractor")


if __name__ == "__main__":
    run()
