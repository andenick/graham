#!/usr/bin/env python3
"""
A04: Tax Incidence

Effective tax rates by sector, size, and over time.
Identifies TCJA (2017) structural break.
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base.parquet"


def analyze(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(subset=["income_tax_expense", "income_before_tax"])
    df = df[df["income_before_tax"] > 0]
    df["etr"] = df["income_tax_expense"] / df["income_before_tax"]
    df = df[(df["etr"] >= -0.5) & (df["etr"] <= 1.0)]

    results = []
    for (sector, year), grp in df.groupby(["sector", "fiscal_year"]):
        if len(grp) < 5:
            continue
        ibt_total = grp["income_before_tax"].sum()
        results.append({
            "sector": sector,
            "fiscal_year": year,
            "n_firms": len(grp),
            "etr_equal_wt": grp["etr"].mean(),
            "etr_income_wt": grp["income_tax_expense"].sum() / ibt_total if ibt_total > 0 else np.nan,
            "etr_median": grp["etr"].median(),
            "etr_p25": grp["etr"].quantile(0.25),
            "etr_p75": grp["etr"].quantile(0.75),
        })

    return pd.DataFrame(results)


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    result = analyze(df)

    out = DATA_DIR / "A04_tax_incidence.csv"
    result.to_csv(out, index=False)
    print(f"Saved: {out} ({len(result):,} rows)")

    print(f"\n--- A04: Tax Incidence ---")
    agg = result.groupby("fiscal_year")["etr_income_wt"].mean()
    pre = agg.loc[2014:2017].mean() if 2014 in agg.index else np.nan
    post = agg.loc[2018:2021].mean() if 2018 in agg.index else np.nan
    print(f"  Pre-TCJA (2014-2017) avg ETR: {pre:.3f}")
    print(f"  Post-TCJA (2018-2021) avg ETR: {post:.3f}")
    if not np.isnan(pre) and not np.isnan(post):
        print(f"  TCJA effect: {(post - pre):.3f} ({(post - pre) / pre * 100:.1f}%)")


if __name__ == "__main__":
    run()
