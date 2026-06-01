#!/usr/bin/env python3
"""
F01: Free Cash Flow Quality & Earnings Obscurance.

Measures real cash generation vs accounting earnings. Identifies where
earnings quality breaks down — the gap between reported profit and actual cash.
"""

from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base.parquet"
MIN_YEAR = 2008


def compute_firm_fcf(df: pd.DataFrame) -> pd.DataFrame:
    df = df[df["fiscal_year"] >= MIN_YEAR].copy()

    # FCF
    df["fcf"] = df["free_cash_flow"].fillna(
        df["operating_cash_flow"] - df["capital_expenditures"]
    )

    # Unlevered FCF: cash available to all capital providers
    tax_rate = df["effective_tax_rate"].fillna(
        (df["income_tax_expense"] / df["income_before_tax"]).clip(0, 0.5)
    ).fillna(0.21)
    df["ufcf"] = (
        df["operating_cash_flow"]
        + df["interest_expense"].fillna(0) * (1 - tax_rate)
        - df["capital_expenditures"].fillna(0)
    )

    # FCF margin
    df["fcf_margin"] = df["fcf"] / df["revenue"].where(df["revenue"] > 0)

    # FCF yield
    shares = df["shares_out_bs"].fillna(df["shares_outstanding"])
    mkt_cap = df["close_price"] * shares
    df["fcf_yield"] = df["fcf"] / mkt_cap.where(mkt_cap > 0)

    # Cash conversion ratio: OCF / NI
    df["cash_conversion"] = (
        df["operating_cash_flow"] / df["net_income"].where(df["net_income"].abs() > 0)
    )

    # Accrual ratio (Sloan 1996)
    df["accrual_ratio"] = (
        (df["net_income"] - df["operating_cash_flow"]) /
        df["total_assets"].where(df["total_assets"] > 0)
    )

    # Quality score (0-4)
    accrual_median = df["accrual_ratio"].median()
    ocf_prev = df.sort_values(["cik", "fiscal_year"]).groupby("cik")["operating_cash_flow"].shift(1)
    df["ocf_growth"] = df["operating_cash_flow"] - ocf_prev

    df["quality_score"] = (
        (df["cash_conversion"] >= 1.0).astype(int) +
        (df["accrual_ratio"] < accrual_median).astype(int) +
        (df["fcf"] > 0).astype(int) +
        (df["ocf_growth"] > 0).astype(int)
    )

    # Winsorize ratios
    for col in ["cash_conversion", "accrual_ratio", "fcf_margin", "fcf_yield"]:
        if col in df.columns:
            lo, hi = df[col].quantile(0.01), df[col].quantile(0.99)
            df[col] = df[col].clip(lo, hi)

    return df


def aggregate_sector_year(firm: pd.DataFrame) -> pd.DataFrame:
    firm = firm[firm["sector"] != "Unknown"]
    agg = firm.groupby(["sector", "fiscal_year"]).agg(
        fcf_margin_median=("fcf_margin", "median"),
        cash_conversion_median=("cash_conversion", "median"),
        accrual_ratio_median=("accrual_ratio", "median"),
        pct_fcf_positive=("fcf", lambda x: (x > 0).mean()),
        pct_high_quality=("quality_score", lambda x: (x >= 3).mean()),
        ufcf_total_bn=("ufcf", lambda x: x.sum() / 1e9),
        n_firms=("cik", "nunique"),
    ).reset_index()
    return agg


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    print(f"Loaded {len(df):,} records")

    firm = compute_firm_fcf(df)

    out_cols = ["cik", "fiscal_year", "sector", "fcf", "ufcf", "fcf_margin", "fcf_yield",
                "cash_conversion", "accrual_ratio", "quality_score"]
    firm_out = firm[out_cols].dropna(subset=["fcf"])

    p1 = DATA_DIR / "F01_firm_fcf.csv"
    firm_out.to_csv(p1, index=False)
    print(f"Saved: {p1} ({len(firm_out):,} rows)")

    agg = aggregate_sector_year(firm)
    p2 = DATA_DIR / "F01_fcf_quality.csv"
    agg.to_csv(p2, index=False)
    print(f"Saved: {p2} ({len(agg):,} rows)")

    # Print summary
    recent = agg[agg["fiscal_year"] >= 2020]
    if not recent.empty:
        print(f"\n--- FCF Quality (2020+) ---")
        summary = recent.groupby("sector").agg(
            cc=("cash_conversion_median", "median"),
            ar=("accrual_ratio_median", "median"),
            fcf_pos=("pct_fcf_positive", "mean"),
            hq=("pct_high_quality", "mean"),
        ).sort_values("cc", ascending=False)
        for sector, row in summary.iterrows():
            print(f"  {sector:30s}  CC={row['cc']:+.2f}  AR={row['ar']:+.3f}  "
                  f"FCF+={row['fcf_pos']:.0%}  HiQ={row['hq']:.0%}")

    # Obscurance detection
    print(f"\n--- Earnings Obscurance (NI >> OCF, 2020+) ---")
    obscured = recent.groupby("sector")["cash_conversion_median"].median()
    for sector in obscured[obscured < 0.8].sort_values().index:
        print(f"  {sector:30s}  CC={obscured[sector]:.2f} — earnings exceed cash by {(1-obscured[sector])*100:.0f}%")


if __name__ == "__main__":
    run()
