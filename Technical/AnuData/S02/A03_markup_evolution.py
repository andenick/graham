#!/usr/bin/env python3
"""
A03: Markup Evolution (De Loecker & Eeckhout)

Are markups rising? Tracks gross margin and operating margin distributions
by sector over time. Revenue-weighted vs equal-weighted.
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base.parquet"


def analyze(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(subset=["gross_profit", "revenue"])
    df = df[df["revenue"] > 0]
    df["gross_margin"] = df["gross_profit"] / df["revenue"]
    df["operating_margin"] = df["operating_income"] / df["revenue"]

    results = []
    for (sector, year), grp in df.groupby(["sector", "fiscal_year"]):
        gm = grp["gross_margin"].dropna()
        om = grp["operating_margin"].dropna()
        if len(gm) < 5:
            continue

        rev_total = grp["revenue"].sum()
        row = {
            "sector": sector,
            "fiscal_year": year,
            "n_firms": len(gm),
            "gm_equal_wt": gm.mean(),
            "gm_revenue_wt": (grp["gross_profit"].sum() / rev_total) if rev_total > 0 else np.nan,
            "gm_p10": gm.quantile(0.10),
            "gm_p25": gm.quantile(0.25),
            "gm_median": gm.median(),
            "gm_p75": gm.quantile(0.75),
            "gm_p90": gm.quantile(0.90),
        }
        if len(om.dropna()) >= 5:
            row["om_equal_wt"] = om.mean()
            row["om_revenue_wt"] = (grp["operating_income"].sum() / rev_total) if rev_total > 0 else np.nan
            row["om_median"] = om.median()

        results.append(row)

    return pd.DataFrame(results)


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print("Loading panel ...")
    df = pd.read_parquet(BASE)

    result = analyze(df)

    out = DATA_DIR / "A03_markup_evolution.csv"
    result.to_csv(out, index=False)
    print(f"Saved: {out} ({len(result):,} rows)")

    print(f"\n--- A03: Markup Evolution ---")
    agg = result.groupby("fiscal_year").agg(
        gm_mean=("gm_revenue_wt", "mean"),
        om_mean=("om_revenue_wt", "mean"),
    )
    decades = [(2000, 2004), (2005, 2009), (2010, 2014), (2015, 2019), (2020, 2024)]
    for s, e in decades:
        dec = agg.loc[s:e]
        if not dec.empty:
            print(f"  {s}-{e}: Gross margin={dec['gm_mean'].mean():.3f}, "
                  f"Operating margin={dec['om_mean'].mean():.3f}")


if __name__ == "__main__":
    run()
