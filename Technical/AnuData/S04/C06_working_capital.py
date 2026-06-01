#!/usr/bin/env python3
"""
C06: Working Capital Dynamics

Are firms running leaner? Working capital / revenue trends.
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base.parquet"


def analyze(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(subset=["current_assets", "current_liabilities", "revenue"])
    df = df[df["revenue"] > 0]
    df["working_capital"] = df["current_assets"] - df["current_liabilities"]
    df["wc_to_revenue"] = df["working_capital"] / df["revenue"]

    results = []
    for (sector, year), grp in df.groupby(["sector", "fiscal_year"]):
        if len(grp) < 5:
            continue
        results.append({
            "sector": sector,
            "fiscal_year": year,
            "n_firms": grp["cik"].nunique(),
            "agg_wc_to_revenue": grp["working_capital"].sum() / grp["revenue"].sum(),
            "median_wc_to_revenue": grp["wc_to_revenue"].median(),
            "median_current_ratio": grp["current_ratio"].median() if "current_ratio" in grp.columns else np.nan,
            "pct_negative_wc": (grp["working_capital"] < 0).mean(),
        })

    return pd.DataFrame(results)


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    result = analyze(df)

    out = DATA_DIR / "C06_working_capital.csv"
    result.to_csv(out, index=False)
    print(f"Saved: {out} ({len(result):,} rows)")

    print(f"\n--- C06: Working Capital ---")
    agg = result.groupby("fiscal_year").agg(
        wc_rev=("agg_wc_to_revenue", "mean"),
        neg_pct=("pct_negative_wc", "mean"),
    )
    for s, e in [(2005, 2009), (2010, 2014), (2015, 2019), (2020, 2025)]:
        dec = agg.loc[s:e]
        if not dec.empty:
            print(f"  {s}-{e}: WC/Rev={dec['wc_rev'].mean():.3f}, "
                  f"% negative WC={dec['neg_pct'].mean():.1%}")


if __name__ == "__main__":
    run()
