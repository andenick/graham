#!/usr/bin/env python3
"""
L07j: Load FFIEC Call Reports — banking regulatory data.

96 bank-quarter records with 164 columns including employees, deposits,
loans, capital ratios, and state location.
"""

from pathlib import Path

import pandas as pd
import os
DATA_ROOT = Path(os.environ.get("DATA_ROOT", "data"))

FFIEC_DIR = DATA_ROOT / "FFIEC_CALL_REPORTS_DATA/DATA"
CROSSWALK = DATA_ROOT / "XBRL_SUPERDATABASE/DATA/reference/unified_bank_crosswalk.csv"
DATA_DIR = Path(__file__).parent / "data"

KEY_COLS = {
    "BANK_NAME": "bank_name", "RSSDID": "rssdid", "CERT": "cert",
    "STALP": "state", "STNAME": "state_name",
    "ASSET": "ffiec_assets", "DEP": "ffiec_deposits",
    "NETINC": "ffiec_net_income", "ROA": "ffiec_roa", "ROE": "ffiec_roe",
    "NUMEMP": "ffiec_employees", "NIMY": "ffiec_nim",
    "RBC1AAJ": "ffiec_tier1_ratio", "LNLSNET": "ffiec_loans_net",
    "REPDTE": "report_date", "TIER": "bank_tier",
}


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    dfs = []
    for fname in ["tier0_financials.csv", "tier1_financials.csv"]:
        path = FFIEC_DIR / fname
        if path.exists():
            df = pd.read_csv(path)
            df["source_file"] = fname
            dfs.append(df)
            print(f"Loaded {fname}: {len(df):,} rows")

    if not dfs:
        print("No FFIEC data found")
        return

    combined = pd.concat(dfs, ignore_index=True)
    present_cols = {k: v for k, v in KEY_COLS.items() if k in combined.columns}
    result = combined[list(present_cols.keys())].rename(columns=present_cols)

    # Parse report date to year
    if "report_date" in result.columns:
        result["report_date"] = pd.to_datetime(result["report_date"], format="%Y%m%d", errors="coerce")
        result["fiscal_year"] = result["report_date"].dt.year

    # Try to build CIK crosswalk
    if CROSSWALK.exists():
        xwalk = pd.read_csv(CROSSWALK, dtype=str)
        print(f"Crosswalk: {len(xwalk):,} entries, cols: {list(xwalk.columns)[:10]}")
        if "rssdid" in xwalk.columns and "cik" in xwalk.columns:
            result["rssdid"] = result["rssdid"].astype(str)
            xwalk["rssdid"] = xwalk["rssdid"].astype(str)
            result = result.merge(xwalk[["rssdid", "cik"]].drop_duplicates(), on="rssdid", how="left")
            matched = result["cik"].notna().sum()
            print(f"  CIK matched: {matched}/{len(result)} ({matched/len(result):.0%})")

    path = DATA_DIR / "ffiec_bank_panel.parquet"
    result.to_parquet(path, index=False)
    print(f"\nSaved: {path} ({len(result):,} rows, {len(result.columns)} cols)")
    print(f"  Banks: {result['bank_name'].nunique() if 'bank_name' in result.columns else 'N/A'}")
    print(f"  States: {result['state'].nunique() if 'state' in result.columns else 'N/A'}")

    if "ffiec_employees" in result.columns:
        top = result.drop_duplicates("bank_name").nlargest(10, "ffiec_employees")
        print(f"\n  Top employers:")
        for _, row in top.iterrows():
            print(f"    {row['bank_name']:50s} {int(row['ffiec_employees']):>10,}")


if __name__ == "__main__":
    run()
