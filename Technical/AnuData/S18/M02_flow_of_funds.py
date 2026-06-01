#!/usr/bin/env python3
"""
M02: Fed Z.1 Flow of Funds — sectoral balance sheets from FRED.

Fetches Z.1 series for nonfinancial corporate, financial, household sectors.
Reconciles Graham panel aggregates against Z.1 totals.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import requests
DATA_ROOT = Path(os.environ.get("DATA_ROOT", "data"))

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base_clean.parquet"
FRED_MACRO = Path(__file__).parent.parent / "S01" / "data" / "fred_macro.parquet"

FRED_API_KEY = os.environ.get("FRED_API_KEY", "")
FRED_BASE_URL = "https://api.stlouisfed.org/fred/series/observations"

Z1_SERIES = {
    "TABSNNCB": ("nfc_total_assets", "Nonfinancial Corporate Total Assets"),
    "TLBSNNCB": ("nfc_total_liabilities", "Nonfinancial Corporate Total Liabilities"),
    "TNWMVNNCB": ("nfc_net_worth", "Nonfinancial Corporate Net Worth (Market Value)"),
    "BOGZ1FL152000005Q": ("hh_total_assets", "Household Total Assets"),
    "BOGZ1FL154190005Q": ("hh_total_liabilities", "Household Total Liabilities"),
    "BOGZ1FL152090005Q": ("hh_net_worth", "Household Net Worth"),
    "CBLBSNNCB": ("nfc_corporate_bonds", "Nonfinancial Corporate Bonds"),
    "NCBCEL": ("nfc_equity_market_value", "Nonfinancial Corporate Equities"),
    "BOGZ1FA106000105Q": ("nfc_internal_funds", "Nonfinancial Corporate Internal Funds"),
    "BOGZ1FA105013265Q": ("nfc_capex", "Nonfinancial Corporate Capital Expenditures"),
}


def fetch_fred_series(series_id: str) -> pd.DataFrame:
    """Fetch a single FRED series."""
    if not FRED_API_KEY:
        return pd.DataFrame()

    params = {
        "series_id": series_id,
        "api_key": FRED_API_KEY,
        "file_type": "json",
        "frequency": "a",
        "observation_start": "2000-01-01",
    }
    try:
        resp = requests.get(FRED_BASE_URL, params=params, timeout=30)
        if resp.status_code == 200:
            data = resp.json().get("observations", [])
            df = pd.DataFrame(data)
            if not df.empty:
                df["value"] = pd.to_numeric(df["value"], errors="coerce")
                df["date"] = pd.to_datetime(df["date"])
                df["year"] = df["date"].dt.year
                return df[["year", "value"]].dropna()
        return pd.DataFrame()
    except Exception:
        return pd.DataFrame()


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if not FRED_API_KEY:
        print("WARNING: FRED_API_KEY not set. Attempting fallback from local FRED data ...")
        # Check pre-fetched FRED data under DATA_ROOT for Z.1 series
        fred_dir = DATA_ROOT / "FRED/data"
        fred_files = list(fred_dir.glob("*money_banking*")) + list(fred_dir.glob("*financial*"))

        z1_data = {}
        for f in fred_files:
            try:
                fdf = pd.read_csv(f)
                if "series_id" in fdf.columns and "value" in fdf.columns:
                    for sid, (col_name, desc) in Z1_SERIES.items():
                        matches = fdf[fdf["series_id"] == sid]
                        if not matches.empty:
                            matches = matches.copy()
                            matches["date"] = pd.to_datetime(matches["date"], errors="coerce")
                            matches["year"] = matches["date"].dt.year
                            matches["value"] = pd.to_numeric(matches["value"], errors="coerce")
                            annual = matches.groupby("year")["value"].mean().reset_index()
                            z1_data[col_name] = annual.set_index("year")["value"]
                            print(f"  Found {sid} ({desc}): {len(annual)} years")
            except Exception:
                continue

        if z1_data:
            z1_df = pd.DataFrame(z1_data)
            z1_df.index.name = "year"
            z1_df = z1_df.reset_index()
            z1_df.to_parquet(DATA_DIR / "z1_sectoral_balance_sheets.parquet", index=False)
            print(f"\nSaved: z1_sectoral_balance_sheets.parquet ({len(z1_df)} years)")
        else:
            print("No Z.1 series found in local FRED data. Set FRED_API_KEY to fetch.")
            # Create empty file to signal attempted
            pd.DataFrame(columns=["year"]).to_parquet(
                DATA_DIR / "z1_sectoral_balance_sheets.parquet", index=False
            )
        return

    # Fetch from FRED API
    print("Fetching Z.1 Flow of Funds from FRED ...")
    z1_data = {}
    for series_id, (col_name, desc) in Z1_SERIES.items():
        print(f"  Fetching {series_id} ({desc}) ...", end=" ")
        result = fetch_fred_series(series_id)
        if not result.empty:
            z1_data[col_name] = result.set_index("year")["value"]
            print(f"{len(result)} years")
        else:
            print("FAILED")

    if not z1_data:
        print("ERROR: No Z.1 data fetched")
        return

    z1_df = pd.DataFrame(z1_data)
    z1_df.index.name = "year"
    z1_df = z1_df.reset_index()

    # Save Z.1 data
    z1_df.to_parquet(DATA_DIR / "z1_sectoral_balance_sheets.parquet", index=False)
    print(f"\nSaved: z1_sectoral_balance_sheets.parquet ({len(z1_df)} years)")

    # --- Panel Reconciliation ---
    print("\n=== Panel Reconciliation ===")
    df = pd.read_parquet(BASE)
    df = df[df["fiscal_year"] >= 2000]

    # Panel aggregates by year (nonfinancial only)
    nf = df[~df["sector"].isin({"Financial Services", "Financials"})]
    panel_agg = nf.groupby("fiscal_year").agg(
        panel_total_assets=("total_assets", "sum"),
        panel_total_liabilities=("total_liabilities", "sum"),
        panel_equity=("stockholders_equity", "sum"),
        panel_net_income=("net_income", "sum"),
        panel_capex=("capital_expenditures", lambda x: x.abs().sum()),
        panel_n_firms=("cik", "nunique"),
    ).reset_index()
    panel_agg.columns = [c.replace("fiscal_year", "year") if c == "fiscal_year" else c for c in panel_agg.columns]
    panel_agg = panel_agg.rename(columns={"fiscal_year": "year"})

    # Merge with Z.1
    recon = panel_agg.merge(z1_df, on="year", how="inner")

    # Z.1 values are in billions, panel in raw dollars
    if "nfc_total_assets" in recon.columns:
        # Auto-detect units: try multipliers until coverage is in 20-200% range
        ratio_raw = recon["panel_total_assets"].median() / recon["nfc_total_assets"].median()
        z1_unit = 1
        for candidate in [1e9, 1e6, 1e3, 1]:
            test_coverage = ratio_raw / candidate * 100
            if 10 < test_coverage < 200:
                z1_unit = candidate
                break
        if z1_unit == 1 and ratio_raw > 1e6:
            z1_unit = 1e9  # default to billions if nothing fits

        recon["coverage_assets_pct"] = recon["panel_total_assets"] / (recon["nfc_total_assets"] * z1_unit) * 100
        print(f"  Z.1 unit multiplier: {z1_unit:.0e}")

        if not recon.empty:
            print(f"  Coverage (panel/Z.1 NFC assets):")
            for _, row in recon[recon["year"] >= 2015].iterrows():
                print(f"    {int(row['year'])}: {row['coverage_assets_pct']:.1f}%")

    recon.to_csv(DATA_DIR / "z1_panel_reconciliation.csv", index=False)
    print(f"Saved: z1_panel_reconciliation.csv")


if __name__ == "__main__":
    run()
