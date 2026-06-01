#!/usr/bin/env python3
"""
F04b: WACC with monthly betas — upgrade from noisy annual betas.

Uses 60-month rolling betas from S07/firm_betas_monthly.parquet for
proper CAPM cost of equity estimation.
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base.parquet"
BETA_FILE = Path(__file__).parent.parent / "S07" / "data" / "firm_betas_monthly.parquet"
OLD_WACC = DATA_DIR / "F04_firm_wacc.csv"
MIN_YEAR = 2008
ERP = 0.06


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    df = df[df["fiscal_year"] >= MIN_YEAR].copy()
    print(f"Loaded {len(df):,} records")

    # Monthly betas
    betas = pd.read_parquet(BETA_FILE)
    print(f"Monthly betas: {len(betas):,} ticker-years, {betas['ticker'].nunique()} tickers")

    # Merge betas via ticker
    df = df.merge(betas, on=["ticker", "fiscal_year"], how="left")
    direct = df["beta_60m"].notna().sum()
    print(f"  Direct beta match: {direct:,} ({direct/len(df):.1%})")

    # Sector average beta fallback
    sector_beta = df.dropna(subset=["beta_60m"]).groupby(["sector", "fiscal_year"])["beta_60m"].median().reset_index()
    sector_beta.columns = ["sector", "fiscal_year", "sector_beta_60m"]
    df = df.merge(sector_beta, on=["sector", "fiscal_year"], how="left")
    df["beta_final"] = df["beta_60m"].fillna(df["sector_beta_60m"]).fillna(1.0)

    # Cost of equity
    rf = df["fed_funds_rate"] / 100
    df["cost_of_equity"] = rf + df["beta_final"] * ERP

    # Cost of debt
    total_debt = df["long_term_debt"].fillna(0) + df["current_liabilities"].fillna(0)
    total_debt = total_debt.where(total_debt > 0, df["total_liabilities"])
    df["implied_rd"] = df["interest_expense"] / total_debt.where(total_debt > 0)
    df.loc[(df["implied_rd"] > 0.30) | (df["implied_rd"] < 0), "implied_rd"] = np.nan

    tax_rate = df["effective_tax_rate"].fillna(
        (df["income_tax_expense"] / df["income_before_tax"]).clip(0, 0.5)
    ).fillna(0.21)
    df["after_tax_rd"] = df["implied_rd"] * (1 - tax_rate)

    # WACC
    shares = df["shares_out_bs"].fillna(df["shares_outstanding"])
    mkt_cap = df["close_price"] * shares
    eq = mkt_cap.fillna(df["stockholders_equity"].clip(lower=0))
    debt = total_debt.fillna(0)
    total_val = eq + debt
    eq_w = eq / total_val.where(total_val > 0)
    debt_w = debt / total_val.where(total_val > 0)
    df["wacc_monthly"] = eq_w * df["cost_of_equity"] + debt_w * df["after_tax_rd"].fillna(0)

    # Value creation
    df["roa_minus_wacc"] = df["roa"] - df["wacc_monthly"]
    df["creates_value"] = df["roa_minus_wacc"] > 0

    # Save
    out_cols = ["cik", "fiscal_year", "sector", "beta_60m", "beta_final",
                "cost_of_equity", "implied_rd", "after_tax_rd", "wacc_monthly",
                "roa", "roa_minus_wacc", "creates_value"]
    firm_out = df[out_cols].dropna(subset=["wacc_monthly"])
    p1 = DATA_DIR / "F04b_firm_wacc_monthly.csv"
    firm_out.to_csv(p1, index=False)
    print(f"Saved: {p1} ({len(firm_out):,} rows)")

    # Compare old vs new
    if OLD_WACC.exists():
        old = pd.read_csv(OLD_WACC, dtype={"cik": str}, usecols=["cik", "fiscal_year", "wacc"])
        old.columns = ["cik", "fiscal_year", "wacc_old"]
        df["cik"] = df["cik"].astype(str)
        comp = df[["cik", "fiscal_year", "wacc_monthly"]].merge(old, on=["cik", "fiscal_year"], how="inner")
        comp = comp.dropna()
        if not comp.empty:
            print(f"\n--- WACC Comparison (old annual β vs new monthly β) ---")
            print(f"  Matched observations: {len(comp):,}")
            print(f"  Old WACC:  mean={comp['wacc_old'].mean():.3f}  std={comp['wacc_old'].std():.3f}")
            print(f"  New WACC:  mean={comp['wacc_monthly'].mean():.3f}  std={comp['wacc_monthly'].std():.3f}")
            print(f"  Correlation: {comp['wacc_old'].corr(comp['wacc_monthly']):.3f}")
            comp.to_csv(DATA_DIR / "F04b_wacc_comparison.csv", index=False)

    # Sector summary
    agg = df[df["sector"] != "Unknown"].dropna(subset=["wacc_monthly"]).groupby(["sector", "fiscal_year"]).agg(
        wacc=("wacc_monthly", "median"), beta=("beta_final", "median"),
        pct_vc=("creates_value", "mean"), n=("cik", "nunique")).reset_index()
    agg.to_csv(DATA_DIR / "F04b_wacc_sector.csv", index=False)

    recent = agg[agg["fiscal_year"] >= 2020]
    if not recent.empty:
        print(f"\n--- WACC with Monthly Betas (2020+) ---")
        for sector, row in recent.groupby("sector")[["wacc", "beta", "pct_vc"]].median().sort_values("wacc", ascending=False).iterrows():
            print(f"  {sector:30s}  WACC={row['wacc']:.1%}  beta={row['beta']:.2f}  Value+={row['pct_vc']:.0%}")


if __name__ == "__main__":
    run()
