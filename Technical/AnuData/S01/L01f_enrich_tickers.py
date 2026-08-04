#!/usr/bin/env python3
"""
L01f: CIK-ticker enrichment.

Fills NaN tickers from SEC EDGAR company_tickers.json and local cache,
then re-merges annual prices for newly-tickered firms.
"""

import json
import time
import warnings
from pathlib import Path

import pandas as pd
import requests
import os
DATA_ROOT = Path(os.environ.get("DATA_ROOT", "data"))

DATA_DIR = Path(__file__).parent / "data"
CLEAN_PATH = DATA_DIR / "graham_base_clean.parquet"
PRICES_PATH = DATA_DIR / "annual_prices.parquet"
TICKERS_CACHE = DATA_ROOT / "XBRL_SUPERDATABASE/manifests/company_tickers_cache.json"
REGISTRY_PATH = DATA_ROOT / "XBRL_SUPERDATABASE/DATA/exports/company_registry.csv"

SEC_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"

# SEC EDGAR fair-access policy requires a descriptive User-Agent carrying a real
# contact address of *whoever is making the request*. Set SEC_USER_AGENT to your
# own value (see .env.example), e.g. "Graham/1.0 you@example.com".
USER_AGENT = os.environ.get("SEC_USER_AGENT", "").strip()
if not USER_AGENT:
    USER_AGENT = "Graham/1.0 (SEC_USER_AGENT unset)"
    warnings.warn(
        "SEC_USER_AGENT is not set. SEC EDGAR fair-access policy "
        "(https://www.sec.gov/os/accessing-edgar-data) requires a descriptive "
        "User-Agent containing your own contact address; requests may be "
        "throttled or refused. Set SEC_USER_AGENT (see .env.example).",
        RuntimeWarning,
        stacklevel=2,
    )


def load_cik_ticker_maps() -> dict[str, str]:
    """Build combined CIK→ticker mapping from all available sources."""
    mapping: dict[str, str] = {}

    # Source 1: local cache
    if TICKERS_CACHE.exists():
        with open(TICKERS_CACHE) as f:
            cache = json.load(f)
        if isinstance(cache, dict):
            for entry in cache.values():
                if isinstance(entry, dict) and "cik_str" in entry and "ticker" in entry:
                    cik = str(entry["cik_str"]).zfill(10)
                    mapping[cik] = entry["ticker"]
                elif isinstance(entry, list) and len(entry) >= 2:
                    cik = str(entry[0]).zfill(10)
                    mapping[cik] = str(entry[1])
        print(f"  Cache: {len(mapping):,} CIK-ticker pairs")

    # Source 2: SEC EDGAR company_tickers.json
    try:
        resp = requests.get(SEC_TICKERS_URL, headers={"User-Agent": USER_AGENT}, timeout=30)
        if resp.status_code == 200:
            data = resp.json()
            n_before = len(mapping)
            for entry in data.values():
                cik = str(entry.get("cik_str", entry.get("cik", ""))).zfill(10)
                ticker = entry.get("ticker", "")
                if cik and ticker and cik not in mapping:
                    mapping[cik] = ticker
            print(f"  SEC EDGAR: +{len(mapping) - n_before:,} new pairs (total {len(mapping):,})")
        else:
            print(f"  SEC EDGAR: HTTP {resp.status_code}, skipping")
    except Exception as e:
        print(f"  SEC EDGAR fetch failed: {e}")

    # Source 3: company_registry.csv
    if REGISTRY_PATH.exists():
        reg = pd.read_csv(REGISTRY_PATH, dtype=str)
        if "cik" in reg.columns and "ticker" in reg.columns:
            n_before = len(mapping)
            for _, row in reg.dropna(subset=["cik", "ticker"]).iterrows():
                cik = str(row["cik"]).zfill(10)
                if cik not in mapping and row["ticker"]:
                    mapping[cik] = row["ticker"]
            print(f"  Registry: +{len(mapping) - n_before:,} new pairs (total {len(mapping):,})")

    return mapping


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(CLEAN_PATH)
    print(f"Loaded {len(df):,} records, {df['cik'].nunique():,} companies")

    # Current ticker coverage
    has_ticker_before = df["ticker"].notna().sum()
    unique_ciks_no_ticker = df[df["ticker"].isna()]["cik"].nunique()
    print(f"\nBefore: {has_ticker_before:,} rows with ticker ({has_ticker_before/len(df)*100:.1f}%)")
    print(f"  {unique_ciks_no_ticker:,} unique CIKs missing ticker")

    # Build mapping
    print("\nBuilding CIK-ticker mapping ...")
    mapping = load_cik_ticker_maps()

    # Fill missing tickers
    missing_mask = df["ticker"].isna()
    filled = 0
    log_rows = []
    for cik in df.loc[missing_mask, "cik"].unique():
        if cik in mapping:
            idx = df[(df["cik"] == cik) & (df["ticker"].isna())].index
            df.loc[idx, "ticker"] = mapping[cik]
            filled += len(idx)
            log_rows.append({"cik": cik, "new_ticker": mapping[cik], "rows_filled": len(idx)})

    has_ticker_after = df["ticker"].notna().sum()
    print(f"\nAfter: {has_ticker_after:,} rows with ticker ({has_ticker_after/len(df)*100:.1f}%)")
    print(f"  Filled {filled:,} rows ({len(log_rows):,} unique CIKs)")

    # Re-merge prices for newly tickered firms
    if PRICES_PATH.exists():
        prices = pd.read_parquet(PRICES_PATH)
        print(f"\nRe-merging prices from {len(prices):,} price records ...")

        # Drop old price columns and re-merge
        price_cols = [c for c in ["close_price", "annual_return"] if c in df.columns]
        if price_cols:
            # Only clear prices for rows that had no ticker before and now do
            newly_tickered = missing_mask & df["ticker"].notna()
            for pc in price_cols:
                df.loc[newly_tickered, pc] = np.nan

        # Merge prices on ticker + fiscal_year
        if "ticker" in prices.columns and "fiscal_year" in prices.columns:
            price_merge = prices[["ticker", "fiscal_year", "close_price"]].copy()
            price_merge = price_merge.drop_duplicates(subset=["ticker", "fiscal_year"], keep="last")

            # Only merge for rows missing price
            needs_price = df["close_price"].isna() & df["ticker"].notna()
            if needs_price.any():
                sub = df.loc[needs_price, ["ticker", "fiscal_year"]].copy()
                sub = sub.merge(price_merge, on=["ticker", "fiscal_year"], how="left")
                n_filled = sub["close_price"].notna().sum()
                df.loc[needs_price, "close_price"] = sub["close_price"].values
                print(f"  Filled {n_filled:,} price values from existing price data")
        elif "year" in prices.columns:
            price_merge = prices.rename(columns={"year": "fiscal_year"})
            if "close" in price_merge.columns:
                price_merge = price_merge.rename(columns={"close": "close_price"})
            price_merge = price_merge[["ticker", "fiscal_year", "close_price"]].drop_duplicates(
                subset=["ticker", "fiscal_year"], keep="last"
            )
            needs_price = df["close_price"].isna() & df["ticker"].notna()
            if needs_price.any():
                sub = df.loc[needs_price, ["ticker", "fiscal_year"]].copy()
                sub = sub.merge(price_merge, on=["ticker", "fiscal_year"], how="left")
                n_filled = sub["close_price"].notna().sum()
                df.loc[needs_price, "close_price"] = sub["close_price"].values
                print(f"  Filled {n_filled:,} price values from existing price data")

    has_price_after = df["close_price"].notna().sum() if "close_price" in df.columns else 0
    print(f"\nPrice coverage: {has_price_after:,} rows ({has_price_after/len(df)*100:.1f}%)")

    # Save
    df.to_parquet(CLEAN_PATH, index=False)
    print(f"\nSaved: {CLEAN_PATH}")

    # Save log
    if log_rows:
        log_df = pd.DataFrame(log_rows)
        log_df.to_csv(DATA_DIR / "ticker_enrichment_log.csv", index=False)
        print(f"Log: {len(log_df):,} CIK-ticker enrichments saved")


if __name__ == "__main__":
    import numpy as np
    run()
