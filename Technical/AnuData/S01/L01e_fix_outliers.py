#!/usr/bin/env python3
"""
L01e: Outlier treatment for Graham panel.

Produces graham_base_clean.parquet with:
  1. Level caps on dividends, buybacks (2x net income per firm-year)
  2. Winsorized ratios at [1st, 99th] percentile
  3. Negative equity flag
  4. Revenue sanity (negative → NaN)
  5. Outlier log tracking every modified value

Does NOT drop rows. Same 119,919 records, just cleaned values.
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
BASE_PATH = DATA_DIR / "graham_base.parquet"
CLEAN_PATH = DATA_DIR / "graham_base_clean.parquet"

RATIO_COLS = ["roa", "roe", "debt_to_equity", "gross_margin", "operating_margin", "net_margin"]


def cap_level(df: pd.DataFrame, col: str, cap_col: str, multiplier: float,
              log: list) -> None:
    """Cap column at multiplier × cap_col per firm-year."""
    if col not in df.columns or cap_col not in df.columns:
        return
    mask = df[col].notna() & df[cap_col].notna()
    cap = df[cap_col].abs() * multiplier
    exceed = mask & (df[col].abs() > cap) & (cap > 0)
    n = exceed.sum()
    if n > 0:
        for idx in df[exceed].index:
            log.append({
                "cik": df.at[idx, "cik"],
                "fiscal_year": df.at[idx, "fiscal_year"],
                "column": col,
                "original": df.at[idx, col],
                "capped_to": np.sign(df.at[idx, col]) * cap.at[idx],
            })
        df.loc[exceed, col] = np.sign(df.loc[exceed, col]) * cap.loc[exceed]
    print(f"  {col}: {n:,} values capped at {multiplier}x {cap_col}")


def winsorize_ratio(df: pd.DataFrame, col: str, lo_q: float, hi_q: float,
                    log: list) -> None:
    """Winsorize a ratio column at given quantiles."""
    if col not in df.columns:
        return
    vals = df[col].dropna()
    if len(vals) < 100:
        return
    lo, hi = vals.quantile(lo_q), vals.quantile(hi_q)

    low_mask = df[col].notna() & (df[col] < lo)
    high_mask = df[col].notna() & (df[col] > hi)

    for idx in df[low_mask].index:
        log.append({
            "cik": df.at[idx, "cik"],
            "fiscal_year": df.at[idx, "fiscal_year"],
            "column": col,
            "original": df.at[idx, col],
            "capped_to": lo,
        })
    for idx in df[high_mask].index:
        log.append({
            "cik": df.at[idx, "cik"],
            "fiscal_year": df.at[idx, "fiscal_year"],
            "column": col,
            "original": df.at[idx, col],
            "capped_to": hi,
        })

    n_lo, n_hi = low_mask.sum(), high_mask.sum()
    df.loc[low_mask, col] = lo
    df.loc[high_mask, col] = hi
    print(f"  {col}: {n_lo:,} low + {n_hi:,} high winsorized at [{lo_q}, {hi_q}]")


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE_PATH)
    print(f"Loaded {len(df):,} records, {df['cik'].nunique():,} companies, {len(df.columns)} columns")

    outlier_log: list[dict] = []

    # 1. Level caps
    print("\n--- Level Caps ---")

    # Compute total dividends for capping
    if "dividends_per_share" in df.columns:
        shares = df["shares_out_bs"].fillna(df.get("shares_outstanding", np.nan))
        df["_total_dividends"] = df["dividends_per_share"] * shares
        cap_level(df, "_total_dividends", "net_income", 2.0, outlier_log)
        # Back-compute capped DPS
        has_shares = shares.notna() & (shares > 0)
        df.loc[has_shares, "dividends_per_share"] = (
            df.loc[has_shares, "_total_dividends"] / shares.loc[has_shares]
        )
        df.drop(columns=["_total_dividends"], inplace=True)

    cap_level(df, "buyback_amount", "net_income", 2.0, outlier_log)

    # Cap total_assets at 99.9th percentile
    if "total_assets" in df.columns:
        ta_cap = df["total_assets"].quantile(0.999)
        exceed = df["total_assets"].notna() & (df["total_assets"] > ta_cap)
        n = exceed.sum()
        for idx in df[exceed].index:
            outlier_log.append({
                "cik": df.at[idx, "cik"],
                "fiscal_year": df.at[idx, "fiscal_year"],
                "column": "total_assets",
                "original": df.at[idx, "total_assets"],
                "capped_to": ta_cap,
            })
        df.loc[exceed, "total_assets"] = ta_cap
        print(f"  total_assets: {n:,} values capped at 99.9th pctl ({ta_cap/1e9:.1f}B)")

    # 2. Ratio winsorization
    print("\n--- Ratio Winsorization ---")
    for col in RATIO_COLS:
        winsorize_ratio(df, col, 0.01, 0.99, outlier_log)

    # 3. Negative equity flag
    print("\n--- Negative Equity Flag ---")
    if "stockholders_equity" in df.columns:
        df["negative_equity"] = df["stockholders_equity"].notna() & (df["stockholders_equity"] < 0)
        n_neg = df["negative_equity"].sum()
        print(f"  {n_neg:,} firm-years with negative equity ({n_neg/len(df)*100:.1f}%)")
    else:
        df["negative_equity"] = False

    # 4. Revenue sanity
    print("\n--- Revenue Sanity ---")
    if "revenue" in df.columns:
        neg_rev = df["revenue"].notna() & (df["revenue"] < 0)
        n_neg = neg_rev.sum()
        for idx in df[neg_rev].index:
            outlier_log.append({
                "cik": df.at[idx, "cik"],
                "fiscal_year": df.at[idx, "fiscal_year"],
                "column": "revenue",
                "original": df.at[idx, "revenue"],
                "capped_to": np.nan,
            })
        df.loc[neg_rev, "revenue"] = np.nan
        print(f"  {n_neg:,} negative revenue values set to NaN")

    # 5. Save outlier log
    if outlier_log:
        log_df = pd.DataFrame(outlier_log)
        log_df.to_csv(DATA_DIR / "outlier_log.csv", index=False)
        print(f"\nOutlier log: {len(log_df):,} modifications saved to outlier_log.csv")
    else:
        print("\nNo outliers found.")

    # 6. Save clean parquet
    df.to_parquet(CLEAN_PATH, index=False)
    print(f"\nSaved: {CLEAN_PATH}")
    print(f"  {len(df):,} records, {len(df.columns)} columns")
    print(f"  New column: negative_equity")


if __name__ == "__main__":
    run()
