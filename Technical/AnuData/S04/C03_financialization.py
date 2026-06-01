#!/usr/bin/env python3
"""
C03: Financialization of Non-Financial Firms

Are non-financial firms earning more from financial activities?
Interest burden, cash/assets ratio, non-operating income share.
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base.parquet"

FINANCIAL_SECTORS = {"Financials", "Financial Services"}


def analyze(df: pd.DataFrame) -> pd.DataFrame:
    df = df[~df["sector"].isin(FINANCIAL_SECTORS)].copy()
    df = df.dropna(subset=["net_income", "operating_income"])
    df = df[df["operating_income"] != 0]

    results = []
    for year, grp in df.groupby("fiscal_year"):
        ni = grp["net_income"].sum()
        oi = grp["operating_income"].sum()
        row = {
            "fiscal_year": year,
            "n_firms": grp["cik"].nunique(),
            "non_operating_share": (ni - oi) / ni if ni != 0 else np.nan,
            "interest_burden": grp["interest_expense"].sum() / oi if grp["interest_expense"].notna().any() and oi > 0 else np.nan,
        }

        if grp["cash_and_equivalents"].notna().any() and grp["total_assets"].notna().any():
            ta = grp[grp["total_assets"] > 0]
            if len(ta) > 0:
                row["cash_to_assets"] = ta["cash_and_equivalents"].sum() / ta["total_assets"].sum()

        if grp["total_assets"].notna().any():
            ta_total = grp["total_assets"].sum()
            if ta_total > 0:
                row["financial_assets_proxy"] = grp["cash_and_equivalents"].sum() / ta_total if grp["cash_and_equivalents"].notna().any() else np.nan

        results.append(row)

    return pd.DataFrame(results)


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    result = analyze(df)

    out = DATA_DIR / "C03_financialization.csv"
    result.to_csv(out, index=False)
    print(f"Saved: {out} ({len(result)} years)")

    print(f"\n--- C03: Financialization ---")
    for s, e in [(2000, 2009), (2010, 2019), (2020, 2025)]:
        dec = result[(result["fiscal_year"] >= s) & (result["fiscal_year"] <= e)]
        if not dec.empty:
            print(f"  {s}-{e}: Non-op share={dec['non_operating_share'].mean():.3f}, "
                  f"Interest burden={dec['interest_burden'].mean():.3f}, "
                  f"Cash/assets={dec.get('cash_to_assets', pd.Series()).mean():.3f}")


if __name__ == "__main__":
    run()
