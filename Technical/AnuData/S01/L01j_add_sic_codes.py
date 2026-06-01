#!/usr/bin/env python3
"""
L01j: Add SIC 4-digit codes from industry_groupings.csv.

Adds: sic_code, sic_2digit, sic_division columns.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import os
DATA_ROOT = Path(os.environ.get("DATA_ROOT", "data"))

DATA_DIR = Path(__file__).parent / "data"
CLEAN_PATH = DATA_DIR / "graham_base_clean.parquet"
INDUSTRY_GROUPINGS = DATA_ROOT / "XBRL_SUPERDATABASE/DATA/groupings/industry_groupings.csv"

SIC_DIVISIONS = {
    range(100, 1000): "A_Agriculture",
    range(1000, 1500): "B_Mining",
    range(1500, 1800): "C_Construction",
    range(2000, 4000): "D_Manufacturing",
    range(4000, 5000): "E_Transport_Utilities",
    range(5000, 5200): "F_Wholesale",
    range(5200, 6000): "G_Retail",
    range(6000, 6800): "H_Finance_Insurance_RE",
    range(7000, 9000): "I_Services",
    range(9100, 9800): "J_Public_Admin",
}


def sic_to_division(sic: float) -> str:
    """Map 4-digit SIC to division letter."""
    if pd.isna(sic):
        return "Unknown"
    sic_int = int(sic)
    for rng, div in SIC_DIVISIONS.items():
        if sic_int in rng:
            return div
    return "K_Other"


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(CLEAN_PATH)
    print(f"Loaded {len(df):,} rows, {df['cik'].nunique():,} firms")

    # Load industry groupings
    ig = pd.read_csv(INDUSTRY_GROUPINGS, dtype=str)
    ig["cik"] = ig["cik"].str.zfill(10)
    ig["sic_code"] = pd.to_numeric(ig["sic_code"], errors="coerce")
    sic_lookup = ig.dropna(subset=["sic_code"]).drop_duplicates("cik")[["cik", "sic_code"]]
    print(f"SIC lookup: {len(sic_lookup):,} CIKs with SIC codes ({sic_lookup['sic_code'].nunique()} unique SIC)")

    # Merge
    if "sic_code" in df.columns:
        df.drop(columns=["sic_code"], inplace=True)
    df = df.merge(sic_lookup, on="cik", how="left")

    sic_coverage = df["sic_code"].notna().sum()
    print(f"\nSIC coverage: {sic_coverage:,} / {len(df):,} ({sic_coverage/len(df)*100:.1f}%)")
    print(f"  Unique CIKs with SIC: {df.loc[df['sic_code'].notna(), 'cik'].nunique():,}")

    # Derived columns
    df["sic_2digit"] = (df["sic_code"] // 100).astype("Int64")
    df["sic_division"] = df["sic_code"].apply(sic_to_division)

    print(f"\nSIC 2-digit: {df['sic_2digit'].nunique()} unique industries")
    print(f"SIC divisions:")
    for div, count in df["sic_division"].value_counts().head(12).items():
        print(f"  {div}: {count:,} rows")

    # Save
    df.to_parquet(CLEAN_PATH, index=False)
    print(f"\nSaved: {CLEAN_PATH} ({len(df.columns)} columns)")


if __name__ == "__main__":
    run()
