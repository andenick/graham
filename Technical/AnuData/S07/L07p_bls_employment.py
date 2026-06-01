#!/usr/bin/env python3
"""
L07p: BLS employment by industry — merge industry-level employment/wages.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import os
DATA_ROOT = Path(os.environ.get("DATA_ROOT", "data"))

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base_clean.parquet"
BLS_DATA = DATA_ROOT / "BLS/data"
FRED_DIR = DATA_ROOT / "FRED/data"

SIC2_TO_BLS_SUPERSECTOR = {
    range(10, 15): "Mining",
    range(15, 18): "Construction",
    range(20, 40): "Manufacturing",
    range(40, 50): "Transport_Utilities",
    range(50, 52): "Wholesale",
    range(52, 60): "Retail",
    range(60, 68): "Financial",
    range(70, 90): "Services",
}


def load_bls_employment() -> pd.DataFrame:
    """Load BLS employment data from DATA_ROOT."""
    bls_files = sorted(BLS_DATA.glob("*bls_data*2005*"))
    if not bls_files:
        bls_files = sorted(BLS_DATA.glob("*bls_data*"))

    for f in bls_files:
        try:
            df = pd.read_csv(f)
            if "series_id" in df.columns and "value" in df.columns:
                print(f"  Loaded BLS: {f.name} ({len(df):,} rows)")
                return df
        except Exception:
            continue
    return pd.DataFrame()


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Load BLS
    print("Loading BLS employment data ...")
    bls = load_bls_employment()

    if bls.empty:
        print("No BLS data found. Computing from FRED ...")

    # Try FRED employment data
    fred_emp_files = sorted(FRED_DIR.glob("*employment*"))
    fred_data = pd.DataFrame()
    for f in fred_emp_files:
        try:
            df = pd.read_csv(f)
            if "series_id" in df.columns:
                fred_data = pd.concat([fred_data, df])
        except Exception:
            continue

    if not fred_data.empty:
        print(f"FRED employment: {len(fred_data):,} rows, {fred_data['series_id'].nunique()} series")

        # Extract annual averages
        fred_data["date"] = pd.to_datetime(fred_data["date"], errors="coerce")
        fred_data["year"] = fred_data["date"].dt.year
        fred_data["value"] = pd.to_numeric(fred_data["value"], errors="coerce")

        annual = fred_data.groupby(["series_id", "year"])["value"].mean().reset_index()

        # Key series
        key_series = {
            "PAYEMS": "total_nonfarm",
            "MANEMP": "manufacturing",
            "USFIRE": "financial",
            "USCONS": "construction",
            "USMINE": "mining",
            "USTRADE": "trade",
            "USINFO": "information",
            "USPRIV": "private_total",
        }

        employment_panel = []
        for sid, label in key_series.items():
            s = annual[annual["series_id"] == sid][["year", "value"]].copy()
            if not s.empty:
                s.columns = ["year", f"emp_{label}"]
                if not employment_panel:
                    employment_panel = [s]
                else:
                    employment_panel.append(s)

        if employment_panel:
            emp_df = employment_panel[0]
            for ep in employment_panel[1:]:
                emp_df = emp_df.merge(ep, on="year", how="outer")
            emp_df = emp_df.sort_values("year")
            emp_df.to_parquet(DATA_DIR / "bls_industry_employment.parquet", index=False)
            print(f"Saved: bls_industry_employment.parquet ({len(emp_df)} years)")

    # Try FRED wage data
    fred_wage_files = sorted(FRED_DIR.glob("*wage*"))
    wage_data = pd.DataFrame()
    for f in fred_wage_files:
        try:
            df = pd.read_csv(f)
            if "series_id" in df.columns:
                wage_data = pd.concat([wage_data, df])
        except Exception:
            continue

    if not wage_data.empty:
        wage_data["date"] = pd.to_datetime(wage_data["date"], errors="coerce")
        wage_data["year"] = wage_data["date"].dt.year
        wage_data["value"] = pd.to_numeric(wage_data["value"], errors="coerce")
        wage_annual = wage_data.groupby(["series_id", "year"])["value"].mean().reset_index()
        wage_annual.to_csv(DATA_DIR / "industry_wage_data.csv", index=False)
        print(f"Saved: industry_wage_data.csv ({len(wage_annual):,} rows)")

    # Compute firm-level employment proxy from panel
    print("\n=== Firm-Level Employment Proxy ===")
    panel = pd.read_parquet(BASE)
    panel = panel[panel["fiscal_year"] >= 2008].copy()

    # Industry average revenue per employee (from BLS)
    # Since we don't have firm-level employees, use industry-level:
    # est_employees = firm_revenue / (industry_total_revenue / industry_employment)
    if "sic_2digit" in panel.columns:
        ind_rev = panel.groupby(["sic_2digit", "fiscal_year"])["revenue"].sum().reset_index()
        ind_rev.columns = ["sic_2digit", "fiscal_year", "industry_total_revenue"]

        # Use SGA as rough labor cost proxy to back into headcount
        # Assume avg compensation ~$70K/yr
        avg_comp = 70000
        panel["est_employees_sga"] = panel["sga_expense"].fillna(0) / avg_comp
        panel["est_employees_sga"] = panel["est_employees_sga"].clip(lower=0)

        n_est = (panel["est_employees_sga"] > 0).sum()
        print(f"  Estimated employees (SGA-based): {n_est:,} firm-years")
        if n_est > 0:
            print(f"  Median est. employees: {panel.loc[panel['est_employees_sga'] > 0, 'est_employees_sga'].median():.0f}")

    print("\nDone.")


if __name__ == "__main__":
    run()
