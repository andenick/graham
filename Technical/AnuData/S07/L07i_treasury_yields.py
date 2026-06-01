#!/usr/bin/env python3
"""
L07i: Fetch Treasury yield curve from FRED.

Gets 1yr, 2yr, 5yr, 10yr, 20yr, 30yr treasury yields plus
term premium (10yr - 1yr slope).
"""

import os
import time
from pathlib import Path

import pandas as pd
import requests

DATA_DIR = Path(__file__).parent / "data"

FRED_API_KEY = os.environ.get("FRED_API_KEY", "")
FRED_BASE = "https://api.stlouisfed.org/fred/series/observations"

YIELD_SERIES = {
    "DGS1": "yield_1yr",
    "DGS2": "yield_2yr",
    "DGS5": "yield_5yr",
    "DGS10": "yield_10yr",
    "DGS20": "yield_20yr",
    "DGS30": "yield_30yr",
}

START = "1980-01-01"
END = "2026-01-01"


def fetch_series(series_id: str) -> pd.Series:
    params = {
        "series_id": series_id,
        "api_key": FRED_API_KEY,
        "file_type": "json",
        "observation_start": START,
        "observation_end": END,
        "frequency": "a",
        "aggregation_method": "avg",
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
    if not FRED_API_KEY:
        raise EnvironmentError("Set FRED_API_KEY environment variable")

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    results = {}
    for series_id, col_name in YIELD_SERIES.items():
        print(f"  Fetching {series_id} ({col_name}) ...")
        try:
            s = fetch_series(series_id)
            results[col_name] = s
            print(f"    {len(s)} observations, {s.index.min()}-{s.index.max()}")
        except Exception as e:
            print(f"    ERROR: {e}")
        time.sleep(0.5)

    if not results:
        print("No yield data fetched.")
        return

    yields = pd.DataFrame(results)
    yields.index.name = "year"
    yields = yields.reset_index()

    if "yield_10yr" in yields.columns and "yield_1yr" in yields.columns:
        yields["term_premium"] = yields["yield_10yr"] - yields["yield_1yr"]

    if "yield_10yr" in yields.columns and "yield_2yr" in yields.columns:
        yields["slope_10_2"] = yields["yield_10yr"] - yields["yield_2yr"]

    path = DATA_DIR / "treasury_yields.parquet"
    yields.to_parquet(path, index=False)
    print(f"\nSaved: {path} ({len(yields)} years, {len(yields.columns)} columns)")
    print(yields.tail(10).to_string(index=False))


if __name__ == "__main__":
    run()
