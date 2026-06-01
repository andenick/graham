#!/usr/bin/env python3
"""
W03: Firm-level credit spreads + inversion signal.

Computes implied credit spreads from debt cost minus treasury yields.
Tests whether spread inversion predicts zombie transitions.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base_clean.parquet"
YIELDS_PATH = Path(__file__).parent.parent / "S07" / "data" / "treasury_yields.parquet"
MIN_YEAR = 2008


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    df = df[df["fiscal_year"] >= MIN_YEAR].copy()
    df = df.dropna(subset=["interest_expense", "total_assets"])
    df = df[df["total_assets"] > 0]
    print(f"Loaded {len(df):,} rows")

    # Compute implied cost of debt
    ltd = df["long_term_debt"].fillna(0)
    cl = df["current_liabilities"].fillna(0)
    ap = df["accounts_payable"].fillna(0)
    std = (cl - ap).clip(lower=0)
    total_debt = ltd + std

    df["implied_rd"] = np.where(
        total_debt > 0,
        df["interest_expense"] / total_debt,
        np.nan
    )
    df["implied_rd"] = df["implied_rd"].clip(0, 0.5)

    # Debt maturity proxy
    df["lt_share"] = np.where(total_debt > 0, ltd / total_debt, np.nan)

    n_rd = df["implied_rd"].notna().sum()
    print(f"Implied Rd: {n_rd:,} observations, median={df['implied_rd'].median():.4f}")

    # Load treasury yields
    if YIELDS_PATH.exists():
        yields = pd.read_parquet(YIELDS_PATH)
        print(f"Treasury yields: {len(yields)} records")

        # Get annual yields
        if "year" in yields.columns:
            yld = yields.rename(columns={"year": "fiscal_year"})
        elif "fiscal_year" in yields.columns:
            yld = yields
        else:
            yld = yields.copy()
            if "date" in yld.columns:
                yld["fiscal_year"] = pd.to_datetime(yld["date"]).dt.year
                yld = yld.groupby("fiscal_year").mean(numeric_only=True).reset_index()

        # Find yield columns
        yield_cols = {}
        for target, candidates in [
            ("y2", ["2yr", "2_year", "GS2", "yield_2yr"]),
            ("y5", ["5yr", "5_year", "GS5", "yield_5yr"]),
            ("y10", ["10yr", "10_year", "GS10", "yield_10yr"]),
        ]:
            for c in candidates:
                if c in yld.columns:
                    yield_cols[target] = c
                    break

        if yield_cols and "fiscal_year" in yld.columns:
            yld_merge = yld[["fiscal_year"] + list(yield_cols.values())].copy()
            for target, source in yield_cols.items():
                yld_merge[target] = pd.to_numeric(yld_merge[source], errors="coerce") / 100
            yld_merge = yld_merge[["fiscal_year"] + list(yield_cols.keys())]
            df = df.merge(yld_merge, on="fiscal_year", how="left")

            # Match maturity: >70% LT → use 10yr, >70% ST → use 2yr, else 5yr
            if "y10" in df.columns and "y2" in df.columns and "y5" in df.columns:
                df["matched_yield"] = np.where(
                    df["lt_share"] > 0.7, df["y10"],
                    np.where(df["lt_share"] < 0.3, df["y2"], df["y5"])
                )
            elif "y5" in df.columns:
                df["matched_yield"] = df["y5"]
            else:
                df["matched_yield"] = np.nan

            # Credit spread
            df["credit_spread"] = df["implied_rd"] - df["matched_yield"]
            n_spread = df["credit_spread"].notna().sum()
            print(f"Credit spreads: {n_spread:,} observations")
            if n_spread > 0:
                print(f"  Median spread: {df['credit_spread'].median()*100:.1f} bps")
        else:
            print("  Could not match yield columns")
            df["credit_spread"] = np.nan
    else:
        print("No treasury yields file found")
        df["credit_spread"] = df["implied_rd"] - 0.03  # rough 3% proxy

    # Winsorize
    for col in ["credit_spread", "implied_rd"]:
        if col in df.columns and df[col].notna().sum() > 100:
            lo, hi = df[col].quantile(0.01), df[col].quantile(0.99)
            df[col] = df[col].clip(lo, hi)

    # --- Spread as zombie predictor ---
    print("\n=== Credit Spread → Zombie Transition ===")
    ie = df["interest_expense"].fillna(0)
    oi = df["operating_income"].fillna(0)
    df["is_zombie"] = (ie > 0) & (oi < ie)

    df = df.sort_values(["cik", "fiscal_year"])
    df["zombie_next"] = df.groupby("cik")["is_zombie"].shift(-1)

    spread_data = df.dropna(subset=["credit_spread", "zombie_next"])
    spread_data = spread_data[~spread_data["is_zombie"]]  # only non-zombies transitioning

    if len(spread_data) > 500:
        spread_data["log_assets"] = np.log(spread_data["total_assets"].clip(lower=1))
        X = sm.add_constant(spread_data[["credit_spread", "log_assets"]])
        try:
            logit = sm.Logit(spread_data["zombie_next"].astype(float), X).fit(disp=0)
            print(f"  β(credit_spread) = {logit.params['credit_spread']:.4f} (p={logit.pvalues['credit_spread']:.4f})")
            print(f"  Odds ratio: {np.exp(logit.params['credit_spread']):.2f}")
            print(f"  N obs: {int(logit.nobs):,}")
        except Exception as e:
            print(f"  Logit error: {e}")

    # --- Aggregate credit conditions ---
    print("\n=== Aggregate Credit Conditions ===")
    annual_spread = df.groupby("fiscal_year").agg(
        median_spread=("credit_spread", "median"),
        mean_spread=("credit_spread", "mean"),
        spread_p90=("credit_spread", lambda x: x.quantile(0.9)),
        median_rd=("implied_rd", "median"),
        n_firms=("cik", "nunique"),
    ).reset_index()

    for _, row in annual_spread.iterrows():
        if pd.notna(row["median_spread"]):
            print(f"  {int(row['fiscal_year'])}: median spread={row['median_spread']*100:.0f}bps, P90={row['spread_p90']*100:.0f}bps")

    # Save
    output_cols = ["cik", "fiscal_year", "implied_rd", "lt_share", "credit_spread",
                   "is_zombie", "sector"]
    result = df[[c for c in output_cols if c in df.columns]]
    result.to_csv(DATA_DIR / "W03_credit_spreads.csv", index=False)
    print(f"\nSaved: W03_credit_spreads.csv ({len(result):,} rows)")

    annual_spread.to_csv(DATA_DIR / "W03_spread_inversion.csv", index=False)
    print(f"Saved: W03_spread_inversion.csv")


if __name__ == "__main__":
    run()
