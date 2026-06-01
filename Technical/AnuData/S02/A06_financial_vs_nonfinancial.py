#!/usr/bin/env python3
"""
A06: Financial vs Non-Financial Profitability

Compares profit dynamics between financial and non-financial firms.
Tracks ROA, ROE, margins, net interest income, loan loss provisions.
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base.parquet"

FINANCIAL_SECTORS = {"Financials", "Financial Services"}


def analyze(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(subset=["net_income", "total_assets"])
    df = df[df["total_assets"] > 0]
    df["is_financial"] = df["sector"].isin(FINANCIAL_SECTORS)

    results = []
    for year, grp in df.groupby("fiscal_year"):
        for label, sub in [("financial", grp[grp["is_financial"]]),
                           ("nonfinancial", grp[~grp["is_financial"]])]:
            if len(sub) < 10:
                continue
            ta = sub["total_assets"].sum()
            row = {
                "fiscal_year": year,
                "group": label,
                "n_firms": sub["cik"].nunique(),
                "total_assets_bn": ta / 1e9,
                "roa": sub["net_income"].sum() / ta,
            }
            eq = sub[sub["stockholders_equity"].notna() & (sub["stockholders_equity"] > 0)]
            if len(eq) > 0:
                row["roe"] = eq["net_income"].sum() / eq["stockholders_equity"].sum()

            has_rev = sub["revenue"].notna() & (sub["revenue"] > 0)
            if has_rev.any():
                rev = sub.loc[has_rev, "revenue"].sum()
                row["net_margin"] = sub.loc[has_rev, "net_income"].sum() / rev
                if sub["operating_income"].notna().any():
                    row["operating_margin"] = sub.loc[has_rev, "operating_income"].sum() / rev

            if label == "financial":
                if sub["net_interest_income"].notna().any():
                    row["net_interest_income_bn"] = sub["net_interest_income"].sum() / 1e9
                if sub["provision_for_loan_losses"].notna().any():
                    row["provision_bn"] = sub["provision_for_loan_losses"].sum() / 1e9

            results.append(row)

    return pd.DataFrame(results)


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    result = analyze(df)

    out = DATA_DIR / "A06_financial_vs_nonfinancial.csv"
    result.to_csv(out, index=False)
    print(f"Saved: {out} ({len(result):,} rows)")

    print(f"\n--- A06: Financial vs Non-Financial ---")
    for grp_name in ["financial", "nonfinancial"]:
        sub = result[(result["group"] == grp_name) & (result["fiscal_year"] >= 2020)]
        if not sub.empty:
            print(f"  {grp_name.title()} (2020+): ROA={sub['roa'].mean():.4f}, "
                  f"ROE={sub.get('roe', pd.Series()).mean():.4f}, "
                  f"n={sub['n_firms'].mean():.0f}")


if __name__ == "__main__":
    run()
