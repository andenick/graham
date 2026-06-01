#!/usr/bin/env python3
"""
B03: Cash Hoarding

Cash-to-assets ratio trends by sector. Why are firms sitting on record cash?
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base.parquet"


def analyze(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(subset=["cash_and_equivalents", "total_assets"])
    df = df[df["total_assets"] > 0]
    df["cash_ratio"] = df["cash_and_equivalents"] / df["total_assets"]

    results = []
    for (sector, year), grp in df.groupby(["sector", "fiscal_year"]):
        if len(grp) < 5:
            continue
        results.append({
            "sector": sector,
            "fiscal_year": year,
            "n_firms": grp["cik"].nunique(),
            "cash_ratio_agg": grp["cash_and_equivalents"].sum() / grp["total_assets"].sum(),
            "cash_ratio_median": grp["cash_ratio"].median(),
            "cash_ratio_p75": grp["cash_ratio"].quantile(0.75),
            "total_cash_bn": grp["cash_and_equivalents"].sum() / 1e9,
            "total_assets_bn": grp["total_assets"].sum() / 1e9,
        })

    return pd.DataFrame(results)


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    result = analyze(df)

    out = DATA_DIR / "B03_cash_hoarding.csv"
    result.to_csv(out, index=False)
    print(f"Saved: {out} ({len(result):,} rows)")

    print(f"\n--- B03: Cash Hoarding ---")
    agg = result.groupby("fiscal_year")["cash_ratio_agg"].mean()
    for s, e in [(2000, 2009), (2010, 2019), (2020, 2025)]:
        dec = agg.loc[s:e]
        if not dec.empty:
            print(f"  {s}-{e}: Avg cash/assets={dec.mean():.3f}")


if __name__ == "__main__":
    run()
