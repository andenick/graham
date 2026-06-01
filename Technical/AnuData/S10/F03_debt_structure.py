#!/usr/bin/env python3
"""
F03: Debt Structure — Interest, Leverage & Debt Architecture.

Maps what firms owe, what they pay, and the implied cost of their borrowing.
"""

from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base.parquet"
MIN_YEAR = 2008


def compute_firm_debt(df: pd.DataFrame) -> pd.DataFrame:
    df = df[df["fiscal_year"] >= MIN_YEAR].copy()

    # Total debt
    df["total_debt"] = df["long_term_debt"].fillna(0) + df["current_liabilities"].fillna(0)
    df.loc[df["total_debt"] == 0, "total_debt"] = df.loc[df["total_debt"] == 0, "total_liabilities"]

    # Net debt
    df["net_debt"] = df["total_debt"] - df["cash_and_equivalents"].fillna(0)

    # EBITDA
    df["ebitda"] = df["operating_income"].fillna(0) + df["depreciation_amortization"].fillna(0)

    # Net debt / EBITDA
    df["nd_ebitda"] = df["net_debt"] / df["ebitda"].where(df["ebitda"] > 0)

    # Interest coverage ratio
    df["icr"] = df["operating_income"] / df["interest_expense"].where(df["interest_expense"] > 0)

    # Implied cost of debt
    df["implied_rd"] = df["interest_expense"] / df["total_debt"].where(df["total_debt"] > 0)

    # Debt maturity proxy
    df["maturity_proxy"] = df["long_term_debt"] / df["total_debt"].where(df["total_debt"] > 0)

    # Interest burden
    df["interest_burden"] = df["interest_expense"] / df["operating_income"].where(df["operating_income"] > 0)

    # Debt service coverage
    df["dscr"] = df["operating_cash_flow"] / (
        df["interest_expense"].fillna(0) + df["current_liabilities"].fillna(0)
    ).where(
        (df["interest_expense"].fillna(0) + df["current_liabilities"].fillna(0)) > 0
    )

    # ICR buckets
    df["icr_bucket"] = pd.cut(
        df["icr"], bins=[-float("inf"), 1, 3, 6, float("inf")],
        labels=["zombie", "stressed", "healthy", "safe"]
    )

    for col in ["nd_ebitda", "icr", "implied_rd", "interest_burden", "dscr"]:
        if col in df.columns:
            lo, hi = df[col].quantile(0.01), df[col].quantile(0.99)
            df[col] = df[col].clip(lo, hi)

    # Sanity: implied_rd should be 0-30%
    df.loc[df["implied_rd"] > 0.30, "implied_rd"] = pd.NA
    df.loc[df["implied_rd"] < 0, "implied_rd"] = pd.NA

    return df


def aggregate(firm: pd.DataFrame) -> pd.DataFrame:
    firm = firm[firm["sector"] != "Unknown"]

    agg = firm.groupby(["sector", "fiscal_year"]).agg(
        implied_rd_median=("implied_rd", "median"),
        icr_median=("icr", "median"),
        nd_ebitda_median=("nd_ebitda", "median"),
        interest_burden_median=("interest_burden", "median"),
        dscr_median=("dscr", "median"),
        maturity_proxy_median=("maturity_proxy", "median"),
        pct_zombie=("icr_bucket", lambda x: (x == "zombie").mean()),
        pct_stressed=("icr_bucket", lambda x: (x == "stressed").mean()),
        pct_healthy=("icr_bucket", lambda x: (x == "healthy").mean()),
        pct_safe=("icr_bucket", lambda x: (x == "safe").mean()),
        n_firms=("cik", "nunique"),
    ).reset_index()

    return agg


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    print(f"Loaded {len(df):,} records")

    firm = compute_firm_debt(df)

    out_cols = ["cik", "fiscal_year", "sector", "total_debt", "net_debt", "ebitda",
                "nd_ebitda", "icr", "implied_rd", "maturity_proxy", "interest_burden",
                "dscr", "icr_bucket"]
    p1 = DATA_DIR / "F03_firm_debt.csv"
    firm[out_cols].dropna(subset=["total_debt"]).to_csv(p1, index=False)
    print(f"Saved: {p1} ({len(firm.dropna(subset=['total_debt'])):,} rows)")

    agg = aggregate(firm)
    p2 = DATA_DIR / "F03_debt_structure.csv"
    agg.to_csv(p2, index=False)
    print(f"Saved: {p2} ({len(agg):,} rows)")

    recent = agg[agg["fiscal_year"] >= 2020]
    if not recent.empty:
        print(f"\n--- Debt Structure (2020+) ---")
        summary = recent.groupby("sector").agg(
            rd=("implied_rd_median", "median"),
            icr=("icr_median", "median"),
            ndeb=("nd_ebitda_median", "median"),
            zom=("pct_zombie", "mean"),
        ).sort_values("rd", ascending=False)
        for sector, row in summary.iterrows():
            print(f"  {sector:30s}  Rd={row['rd']:.1%}  ICR={row['icr']:.1f}  "
                  f"ND/EBITDA={row['ndeb']:.1f}x  Zombie={row['zom']:.0%}")


if __name__ == "__main__":
    run()
