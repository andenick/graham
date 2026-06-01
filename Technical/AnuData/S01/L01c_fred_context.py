#!/usr/bin/env python3
"""
L01c: Fetch FRED macro context for Graham political economy analysis.

Fetches annual macro variables for overlaying on firm-level SEC panel:
GDP deflator, fed funds rate, NBER recessions, corporate profits, GDP, S&P 500.

Output: S01/data/fred_macro.parquet
"""

import os
import time
from pathlib import Path

import pandas as pd
import requests

DATA_DIR = Path(__file__).parent / "data"
OUTPUT_PATH = DATA_DIR / "fred_macro.parquet"

FRED_API_KEY = os.environ.get("FRED_API_KEY", "")
FRED_BASE = "https://api.stlouisfed.org/fred/series/observations"

SERIES = {
    "GDPDEF": {"name": "gdp_deflator", "freq": "a", "agg": "avg"},
    "FEDFUNDS": {"name": "fed_funds_rate", "freq": "a", "agg": "avg"},
    "USREC": {"name": "recession", "freq": "a", "agg": "max"},
    "A445RC1Q027SBEA": {"name": "bea_corporate_profits_bn", "freq": "a", "agg": "sum"},
    "GDP": {"name": "nominal_gdp_bn", "freq": "a", "agg": "last"},
    "SP500": {"name": "sp500_index", "freq": "a", "agg": "last"},
}

START = "1980-01-01"
END = "2026-01-01"


def fetch_series(series_id: str, freq: str = "a", agg: str = "avg") -> pd.Series:
    """Fetch a single FRED series as annual data."""
    params = {
        "series_id": series_id,
        "api_key": FRED_API_KEY,
        "file_type": "json",
        "observation_start": START,
        "observation_end": END,
        "frequency": freq,
        "aggregation_method": agg,
    }
    r = requests.get(FRED_BASE, params=params, timeout=30)
    r.raise_for_status()
    obs = r.json().get("observations", [])

    rows = []
    for o in obs:
        try:
            val = float(o["value"])
            year = int(o["date"][:4])
            rows.append({"year": year, "value": val})
        except (ValueError, KeyError):
            continue

    if not rows:
        return pd.Series(dtype=float)

    s = pd.DataFrame(rows).drop_duplicates(subset=["year"], keep="last")
    return s.set_index("year")["value"]


def run():
    """Fetch all FRED series and save as parquet."""
    if not FRED_API_KEY:
        raise EnvironmentError("Set FRED_API_KEY environment variable (get one at https://fred.stlouisfed.org/docs/api/api_key.html)")

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    results = {}
    for series_id, meta in SERIES.items():
        print(f"  Fetching {series_id} ({meta['name']}) ...")
        try:
            s = fetch_series(series_id, meta["freq"], meta["agg"])
            results[meta["name"]] = s
            print(f"    {len(s)} observations, {s.index.min()}-{s.index.max()}")
        except Exception as e:
            print(f"    ERROR: {e}")
        time.sleep(0.5)

    if not results:
        print("No FRED data fetched.")
        return

    macro = pd.DataFrame(results)
    macro.index.name = "year"
    macro = macro.reset_index()

    # Compute real GDP deflator index (2017=100 → ratio for deflating)
    if "gdp_deflator" in macro.columns:
        base_val = macro.loc[macro["year"] == 2017, "gdp_deflator"]
        if not base_val.empty:
            macro["deflator_ratio"] = macro["gdp_deflator"] / base_val.iloc[0]

    macro.to_parquet(OUTPUT_PATH, index=False)
    print(f"\nSaved: {OUTPUT_PATH} ({len(macro)} years, {len(macro.columns)} columns)")
    print(f"  Columns: {list(macro.columns)}")
    print(macro.tail(5).to_string(index=False))


if __name__ == "__main__":
    run()
