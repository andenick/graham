#!/usr/bin/env python3
"""
B04: Leverage Cycles (Minsky Dynamics)

Debt/equity cycles overlaid with recessions and fed funds rate.
Classifies firms into hedge/speculative/Ponzi via interest coverage.
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base.parquet"


def analyze(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(subset=["total_assets"])
    df = df[df["total_assets"] > 0]

    results = []
    for year, grp in df.groupby("fiscal_year"):
        row = {"fiscal_year": year, "n_firms": grp["cik"].nunique()}

        # Aggregate leverage
        has_de = grp["long_term_debt"].notna() & grp["stockholders_equity"].notna() & (grp["stockholders_equity"] > 0)
        if has_de.any():
            de = grp[has_de]
            row["agg_de_ratio"] = de["long_term_debt"].sum() / de["stockholders_equity"].sum()
            row["median_de_ratio"] = (de["long_term_debt"] / de["stockholders_equity"]).median()

        row["agg_leverage"] = grp["total_liabilities"].sum() / grp["total_assets"].sum() if grp["total_liabilities"].notna().any() else np.nan

        # Minsky classification via interest coverage
        has_icr = grp["operating_income"].notna() & grp["interest_expense"].notna() & (grp["interest_expense"] > 0)
        if has_icr.any():
            icr_firms = grp[has_icr].copy()
            icr_firms["icr"] = icr_firms["operating_income"] / icr_firms["interest_expense"]

            row["n_icr_firms"] = len(icr_firms)
            row["pct_hedge"] = (icr_firms["icr"] > 3).mean()        # comfortably covers interest
            row["pct_speculative"] = ((icr_firms["icr"] > 1) & (icr_firms["icr"] <= 3)).mean()
            row["pct_ponzi"] = (icr_firms["icr"] <= 1).mean()        # can't cover interest from operations
            row["median_icr"] = icr_firms["icr"].median()

        # FRED context
        if "fed_funds_rate" in grp.columns:
            row["fed_funds_rate"] = grp["fed_funds_rate"].iloc[0]

        results.append(row)

    return pd.DataFrame(results)


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    result = analyze(df)

    out = DATA_DIR / "B04_leverage_cycles.csv"
    result.to_csv(out, index=False)
    print(f"Saved: {out} ({len(result)} years)")

    print(f"\n--- B04: Leverage Cycles (Minsky) ---")
    for s, e in [(2000, 2007), (2008, 2009), (2010, 2019), (2020, 2025)]:
        dec = result[(result["fiscal_year"] >= s) & (result["fiscal_year"] <= e)]
        if not dec.empty and "pct_ponzi" in dec.columns:
            label = {(2008, 2009): "GFC"}.get((s, e), f"{s}-{e}")
            print(f"  {label}: Hedge={dec['pct_hedge'].mean():.1%}, "
                  f"Speculative={dec['pct_speculative'].mean():.1%}, "
                  f"Ponzi={dec['pct_ponzi'].mean():.1%}, "
                  f"D/E={dec.get('agg_de_ratio', pd.Series()).mean():.2f}")


if __name__ == "__main__":
    run()
