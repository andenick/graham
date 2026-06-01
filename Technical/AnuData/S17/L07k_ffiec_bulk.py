#!/usr/bin/env python3
"""
L07k: FFIEC Bulk Call Reports — expand banking panel from 240 to full bulk.

Loads tier0 (GSIBs) and tier1 (large banks) FFIEC data,
standardizes columns, computes banking-specific metrics.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import os
DATA_ROOT = Path(os.environ.get("DATA_ROOT", "data"))

DATA_DIR = Path(__file__).parent / "data"
FFIEC_DIR = DATA_ROOT / "FFIEC_CALL_REPORTS_DATA/DATA"

KEEP_COLS = {
    "CERT": "cert",
    "RSSDID": "rssdid",
    "BANK_NAME": "bank_name",
    "ASSET": "total_assets",
    "NUMEMP": "employees",
    "NETINC": "net_income",
    "ROA": "roa",
    "ROE": "roe",
    "EQ": "equity",
    "LIAB": "liabilities",
    "DEP": "deposits",
    "LNLSNET": "loans_net",
    "NIM": "nim",
    "NIMY": "nim_yield",
    "INTINC": "interest_income",
    "EINTEXP": "interest_expense",
    "REPDTE": "report_date",
    "STNAME": "state",
    "CITY": "city",
    "TIER": "tier",
    "ASSET_TIER": "asset_tier",
    "STALP": "state_code",
    "NOIJ": "noninterest_income",
    "ITAX": "income_tax",
    "CHBAL": "cash_balances",
    "LNLSDEPR": "loan_loss_provision_rate",
    "DEPDOM": "deposits_domestic",
    "DEPFOR": "deposits_foreign",
    "COREDEP": "core_deposits",
    "P3ASSET": "past_due_30_89",
    "P9ASSET": "past_due_90_plus",
    "TRADE": "trading_assets",
    "FLDOFF": "num_offices",
}


def load_and_standardize(path: Path, tier_label: str) -> pd.DataFrame:
    """Load a tier CSV and standardize columns."""
    df = pd.read_csv(path, dtype=str)
    print(f"  {tier_label}: {len(df):,} records, {len(df.columns)} columns")

    # Keep only columns we have mappings for
    available = {k: v for k, v in KEEP_COLS.items() if k in df.columns}
    df = df[list(available.keys())].rename(columns=available)

    # Convert numeric columns
    numeric_cols = [
        "total_assets", "employees", "net_income", "roa", "roe", "equity",
        "liabilities", "deposits", "loans_net", "nim", "nim_yield",
        "interest_income", "interest_expense", "noninterest_income",
        "income_tax", "cash_balances", "loan_loss_provision_rate",
        "deposits_domestic", "deposits_foreign", "core_deposits",
        "past_due_30_89", "past_due_90_plus", "trading_assets", "num_offices",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Parse report date
    if "report_date" in df.columns:
        df["report_date"] = pd.to_datetime(df["report_date"], format="%Y%m%d", errors="coerce")
        df["fiscal_year"] = df["report_date"].dt.year

    df["source_tier"] = tier_label
    return df


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    tier0_path = FFIEC_DIR / "tier0_financials.csv"
    tier1_path = FFIEC_DIR / "tier1_financials.csv"

    dfs = []
    print("Loading FFIEC Call Reports ...")
    if tier0_path.exists():
        dfs.append(load_and_standardize(tier0_path, "Tier0_GSIB"))
    if tier1_path.exists():
        dfs.append(load_and_standardize(tier1_path, "Tier1_Large"))

    if not dfs:
        print("ERROR: No FFIEC data files found")
        return

    panel = pd.concat(dfs, ignore_index=True)
    print(f"\nCombined: {len(panel):,} records, {panel['cert'].nunique()} unique banks")

    # Compute banking-specific metrics
    print("\nComputing banking metrics ...")

    # Efficiency ratio = noninterest_expense / (NII + noninterest_income)
    total_revenue = panel["interest_income"].fillna(0) - panel["interest_expense"].fillna(0) + panel["noninterest_income"].fillna(0)
    nonint_expense = panel["total_assets"].fillna(0) * 0  # placeholder — need opex
    # Use inverse: total_assets * ROA ≈ net_income, and efficiency ≈ 1 - (NI/revenue)
    panel["revenue_proxy"] = total_revenue
    panel["efficiency_ratio"] = np.where(
        total_revenue > 0,
        1 - (panel["net_income"].fillna(0) / total_revenue),
        np.nan,
    )

    # Loan-to-deposit ratio
    panel["loan_deposit_ratio"] = np.where(
        panel["deposits"].fillna(0) > 0,
        panel["loans_net"].fillna(0) / panel["deposits"],
        np.nan,
    )

    # NPL ratio (past due 90+ / loans)
    panel["npl_ratio"] = np.where(
        panel["loans_net"].fillna(0) > 0,
        panel["past_due_90_plus"].fillna(0) / panel["loans_net"],
        np.nan,
    )

    # Capital adequacy (equity / assets)
    panel["capital_ratio"] = np.where(
        panel["total_assets"].fillna(0) > 0,
        panel["equity"].fillna(0) / panel["total_assets"],
        np.nan,
    )

    # Cash ratio
    panel["cash_ratio"] = np.where(
        panel["total_assets"].fillna(0) > 0,
        panel["cash_balances"].fillna(0) / panel["total_assets"],
        np.nan,
    )

    # Save full panel
    panel.to_parquet(DATA_DIR / "ffiec_full_panel.parquet", index=False)
    print(f"Saved: {DATA_DIR / 'ffiec_full_panel.parquet'} ({len(panel):,} records)")

    # Annual summary
    if "fiscal_year" in panel.columns:
        summary = panel.groupby("fiscal_year").agg(
            n_banks=("cert", "nunique"),
            total_assets=("total_assets", "sum"),
            total_deposits=("deposits", "sum"),
            total_loans=("loans_net", "sum"),
            total_equity=("equity", "sum"),
            total_employees=("employees", "sum"),
            avg_roa=("roa", "mean"),
            avg_roe=("roe", "mean"),
            avg_nim=("nim_yield", "mean"),
            avg_capital_ratio=("capital_ratio", "mean"),
        ).reset_index()
        summary.to_csv(DATA_DIR / "ffiec_summary.csv", index=False)
        print(f"Saved: {DATA_DIR / 'ffiec_summary.csv'}")

    # Top 10 by assets
    print("\nTop 10 banks by total assets:")
    top10 = panel.nlargest(10, "total_assets")[["bank_name", "total_assets", "employees", "state"]].copy()
    top10["total_assets_B"] = (top10["total_assets"] / 1e9).round(1)
    for _, row in top10.iterrows():
        print(f"  {row['bank_name']}: ${row['total_assets_B']:.0f}B, {row.get('employees', 'N/A')} employees")


if __name__ == "__main__":
    run()
