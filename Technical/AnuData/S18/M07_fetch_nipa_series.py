#!/usr/bin/env python3
"""
M07: Fetch NIPA reference series from FRED for macro mapping.

Gets national accounts aggregates needed to compare panel data to the economy.
"""

import os
import time
from pathlib import Path

import pandas as pd
import requests

DATA_DIR = Path(__file__).parent / "data"

FRED_API_KEY = os.environ.get("FRED_API_KEY", "")
FRED_BASE = "https://api.stlouisfed.org/fred/series/observations"

SERIES = {
    "GDP": {"name": "nominal_gdp_bn", "freq": "a", "agg": "last", "mult": 1},
    "A191RL1Q225SBEA": {"name": "real_gdp_growth_pct", "freq": "a", "agg": "avg", "mult": 1},
    "W270RE1A156NBEA": {"name": "corp_profits_pct_gdp", "freq": "a", "agg": "avg", "mult": 1},
    "A445RC1A027SBEA": {"name": "corp_profits_bn", "freq": "a", "agg": "last", "mult": 1},
    "W209RC1A027NBEA": {"name": "compensation_bn", "freq": "a", "agg": "last", "mult": 1},
    "PNFI": {"name": "private_nonres_inv_bn", "freq": "a", "agg": "last", "mult": 1},
    "Y001RC1A027NBEA": {"name": "gross_domestic_income_bn", "freq": "a", "agg": "last", "mult": 1},
    "A024RC1A027NBEA": {"name": "cfc_private_bn", "freq": "a", "agg": "last", "mult": 1},
    "B703RE1A156NBEA": {"name": "corp_net_cashflow_pct_gdp", "freq": "a", "agg": "avg", "mult": 1},
    "PAYEMS": {"name": "total_nonfarm_employment_k", "freq": "a", "agg": "avg", "mult": 1},
    "A053RC1A027NBEA": {"name": "corp_taxes_bn", "freq": "a", "agg": "last", "mult": 1},
    "W272RC1A027NBEA": {"name": "net_dividends_bn", "freq": "a", "agg": "last", "mult": 1},
    "W273RC1A027NBEA": {"name": "undistributed_profits_bn", "freq": "a", "agg": "last", "mult": 1},
    "W260RC1A027NBEA": {"name": "net_interest_bn", "freq": "a", "agg": "last", "mult": 1},
}

START = "1980-01-01"
END = "2026-01-01"


def fetch_series(series_id: str, freq: str = "a", agg: str = "avg") -> pd.Series:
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
    if not FRED_API_KEY:
        raise EnvironmentError("Set FRED_API_KEY environment variable")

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
        print("No NIPA data fetched.")
        return

    nipa = pd.DataFrame(results)
    nipa.index.name = "year"
    nipa = nipa.reset_index()

    path = DATA_DIR / "M07_nipa_reference.parquet"
    nipa.to_parquet(path, index=False)
    print(f"\nSaved: {path} ({len(nipa)} years, {len(nipa.columns)} columns)")
    print(f"Columns: {list(nipa.columns)}")
    print(nipa.tail(5).to_string(index=False))


if __name__ == "__main__":
    run()
