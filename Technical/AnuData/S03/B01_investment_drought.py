#!/usr/bin/env python3
"""
B01: Investment Drought

Are firms underinvesting? Net investment = capex - depreciation.
Replacement ratio, investment rate, capital intensity by sector × year.
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base.parquet"


def analyze(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(subset=["capital_expenditures", "depreciation_amortization"])
    df = df[(df["capital_expenditures"] != 0) & (df["depreciation_amortization"] > 0)]

    # capex is often reported negative in cash flow statements
    df["capex_abs"] = df["capital_expenditures"].abs()
    df["net_investment"] = df["capex_abs"] - df["depreciation_amortization"]
    df["replacement_ratio"] = df["capex_abs"] / df["depreciation_amortization"]

    results = []
    for (sector, year), grp in df.groupby(["sector", "fiscal_year"]):
        if len(grp) < 5:
            continue
        row = {
            "sector": sector,
            "fiscal_year": year,
            "n_firms": grp["cik"].nunique(),
            "total_capex": grp["capex_abs"].sum(),
            "total_depreciation": grp["depreciation_amortization"].sum(),
            "total_net_investment": grp["net_investment"].sum(),
            "agg_replacement_ratio": grp["capex_abs"].sum() / grp["depreciation_amortization"].sum(),
            "median_replacement_ratio": grp["replacement_ratio"].median(),
            "pct_expanding": (grp["replacement_ratio"] > 1).mean(),
        }
        if grp["total_assets"].notna().any():
            ta = grp[grp["total_assets"] > 0]
            if len(ta) > 0:
                row["investment_rate"] = ta["capex_abs"].sum() / ta["total_assets"].sum()
        if "ppe_net" in grp.columns and grp["ppe_net"].notna().any():
            ppe = grp[grp["ppe_net"] > 0]
            if len(ppe) > 0:
                row["capex_to_ppe"] = ppe["capex_abs"].sum() / ppe["ppe_net"].sum()
        results.append(row)

    return pd.DataFrame(results)


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    result = analyze(df)

    out = DATA_DIR / "B01_investment_drought.csv"
    result.to_csv(out, index=False)
    print(f"Saved: {out} ({len(result):,} rows)")

    print(f"\n--- B01: Investment Drought ---")
    agg = result.groupby("fiscal_year").agg(
        replacement=("agg_replacement_ratio", "mean"),
        pct_expanding=("pct_expanding", "mean"),
    )
    for s, e in [(2000, 2009), (2010, 2019), (2020, 2025)]:
        dec = agg.loc[s:e]
        if not dec.empty:
            print(f"  {s}-{e}: Replacement ratio={dec['replacement'].mean():.2f}, "
                  f"% expanding={dec['pct_expanding'].mean():.1%}")


if __name__ == "__main__":
    run()
