#!/usr/bin/env python3
"""
L01d: Enhance graham_base panel with derived columns and additional XBRL data.

Enhancements:
  1. Compute missing derived ratios (ROA, ROE, D/E, margins)
  2. Backfill revenue from revenue_alt/revenue_contract
  3. Compute EPS from net_income / shares where missing
  4. Extract additional XBRL concepts from companyfacts.zip:
     - InventoryNet, AccountsReceivableNetCurrent, AccountsPayableCurrent
     - WeightedAverageNumberOfDilutedSharesOutstanding
     - AdvertisingExpense, AmortizationOfIntangibleAssets
  5. Expand price coverage for tickers missing yfinance data

Output: overwrites S01/data/graham_base.parquet with enhanced panel
"""

import json
import time
import zipfile
from pathlib import Path

import pandas as pd
import os
DATA_ROOT = Path(os.environ.get("DATA_ROOT", "data"))

COMPANYFACTS_PATH = DATA_ROOT / "XBRL_SUPERDATABASE/DATA/companyfacts.zip"
DATA_DIR = Path(__file__).parent / "data"
BASE_PATH = DATA_DIR / "graham_base.parquet"
PRICES_PATH = DATA_DIR / "annual_prices.parquet"

ADDITIONAL_CONCEPTS = {
    "InventoryNet": "inventory",
    "AccountsReceivableNetCurrent": "accounts_receivable",
    "AccountsReceivableNet": "accounts_receivable",
    "AccountsPayableCurrent": "accounts_payable",
    "AccountsPayable": "accounts_payable",
    "WeightedAverageNumberOfDilutedSharesOutstanding": "shares_diluted_weighted",
    "WeightedAverageNumberOfSharesOutstandingBasic": "shares_basic_weighted",
    "AdvertisingExpense": "advertising_expense",
    "AmortizationOfIntangibleAssets": "amortization_intangibles",
    "AssetImpairmentCharges": "impairment_charges",
    "DeferredIncomeTaxExpenseBenefit": "deferred_tax",
    "EffectiveIncomeTaxRateContinuingOperations": "effective_tax_rate",
    "NumberOfStores": "num_stores",
}


def _fill_ratio(df: pd.DataFrame, target: str, numerator: str, denominator: str,
                 denom_positive: bool = True) -> None:
    """Fill a ratio column where missing, from numerator/denominator."""
    denom_ok = df[denominator].notna()
    if denom_positive:
        denom_ok = denom_ok & (df[denominator] > 0)
    else:
        denom_ok = denom_ok & (df[denominator].abs() > 0)

    mask = denom_ok & df[numerator].notna() & df[target].isna()
    before = df[target].notna().sum()
    df.loc[mask, target] = df.loc[mask, numerator] / df.loc[mask, denominator]
    after = df[target].notna().sum()
    print(f"  {target}: {before:,} -> {after:,} (+{after - before:,})")


def compute_derived_ratios(df: pd.DataFrame) -> pd.DataFrame:
    """Compute ROA, ROE, D/E, and margins from raw components."""
    print("Computing derived ratios ...")
    _fill_ratio(df, "roa", "net_income", "total_assets")
    _fill_ratio(df, "roe", "net_income", "stockholders_equity", denom_positive=False)
    _fill_ratio(df, "debt_to_equity", "total_liabilities", "stockholders_equity", denom_positive=False)
    _fill_ratio(df, "operating_margin", "operating_income", "revenue")
    _fill_ratio(df, "gross_margin", "gross_profit", "revenue")
    _fill_ratio(df, "net_margin", "net_income", "revenue")
    return df


def backfill_revenue(df: pd.DataFrame) -> pd.DataFrame:
    """Fill revenue gaps from revenue_alt and revenue_contract."""
    print("Backfilling revenue ...")
    before = df["revenue"].notna().sum()

    mask = df["revenue"].isna() & df["revenue_alt"].notna()
    df.loc[mask, "revenue"] = df.loc[mask, "revenue_alt"]

    mask = df["revenue"].isna() & df["revenue_contract"].notna()
    df.loc[mask, "revenue"] = df.loc[mask, "revenue_contract"]

    after = df["revenue"].notna().sum()
    print(f"  Revenue: {before:,} -> {after:,} (+{after - before:,})")
    return df


def compute_eps(df: pd.DataFrame) -> pd.DataFrame:
    """Compute EPS from net_income / shares where missing."""
    print("Computing EPS where missing ...")
    before = df["eps_diluted"].notna().sum()

    shares = df["shares_out_bs"].fillna(df["shares_outstanding"])
    mask = df["eps_diluted"].isna() & df["net_income"].notna() & shares.notna() & (shares > 0)
    df.loc[mask, "eps_diluted"] = df.loc[mask, "net_income"] / shares[mask]

    after = df["eps_diluted"].notna().sum()
    print(f"  EPS: {before:,} -> {after:,} (+{after - before:,})")
    return df


def extract_additional_concepts(ciks: set[str]) -> pd.DataFrame:
    """Extract additional XBRL concepts from companyfacts.zip."""
    if not COMPANYFACTS_PATH.exists():
        print(f"  WARNING: {COMPANYFACTS_PATH} not found")
        return pd.DataFrame()

    print(f"Extracting {len(ADDITIONAL_CONCEPTS)} additional concepts from companyfacts.zip ...")

    rows = []
    processed = 0

    with zipfile.ZipFile(COMPANYFACTS_PATH, "r") as zf:
        entries = [e for e in zf.namelist() if e.endswith(".json")]

        for entry in entries:
            cik_str = entry.replace("CIK", "").replace(".json", "").zfill(10)
            if cik_str not in ciks:
                continue

            try:
                with zf.open(entry) as f:
                    raw = f.read()
                    if len(raw) < 10:
                        continue
                    data = json.loads(raw)
            except (json.JSONDecodeError, KeyError):
                continue

            us_gaap = data.get("facts", {}).get("us-gaap", {})

            for concept, info in us_gaap.items():
                if concept not in ADDITIONAL_CONCEPTS:
                    continue
                col_name = ADDITIONAL_CONCEPTS[concept]
                for unit, observations in info.get("units", {}).items():
                    if unit not in ("USD", "shares", "USD/shares", "pure"):
                        continue
                    for obs in observations:
                        form = obs.get("form", "")
                        if form not in ("10-K", "10-K/A", "20-F"):
                            continue
                        rows.append({
                            "cik": cik_str,
                            "col": col_name,
                            "year": int(obs.get("end", "2000")[:4]) if obs.get("end") else None,
                            "val": obs.get("val"),
                        })

            processed += 1
            if processed % 2000 == 0:
                print(f"  Processed {processed:,} companies, {len(rows):,} facts ...")

    print(f"  Processed {processed:,} companies, {len(rows):,} new facts")

    if not rows:
        return pd.DataFrame()

    facts = pd.DataFrame(rows)
    facts = facts.dropna(subset=["year"])
    facts["year"] = facts["year"].astype(int)
    facts = facts[(facts["year"] >= 1980) & (facts["year"] <= 2026)]

    pivoted = facts.sort_values(["cik", "year", "col"]).drop_duplicates(
        subset=["cik", "year", "col"], keep="last"
    ).pivot_table(
        index=["cik", "year"], columns="col", values="val", aggfunc="last"
    ).reset_index()
    pivoted.columns.name = None

    print(f"  Pivoted: {len(pivoted):,} company-years, columns: {[c for c in pivoted.columns if c not in ('cik','year')]}")
    return pivoted


def expand_price_coverage(df: pd.DataFrame) -> pd.DataFrame:
    """Fetch prices for tickers that have no yfinance coverage yet."""
    tickers_with_price = set(df[df["close_price"].notna()]["ticker"].dropna().unique())
    all_tickers = set(df["ticker"].dropna().unique())
    missing_tickers = sorted(all_tickers - tickers_with_price)
    missing_tickers = [t for t in missing_tickers if isinstance(t, str) and len(t) <= 6 and t.isalpha()]

    if not missing_tickers:
        print("  All tickers already have price coverage")
        return df

    print(f"Fetching prices for {len(missing_tickers)} tickers without coverage ...")

    try:
        import yfinance as yf
    except ImportError:
        print("  WARNING: yfinance not installed, skipping price expansion")
        return df

    batch_size = 50
    delay = 2.0
    all_rows = []
    batches = [missing_tickers[i:i + batch_size] for i in range(0, len(missing_tickers), batch_size)]

    for batch_idx, batch in enumerate(batches):
        batch_str = " ".join(batch)
        try:
            data = yf.download(
                batch_str,
                start="2014-01-01",
                end="2026-01-15",
                interval="1mo",
                auto_adjust=True,
                progress=False,
                threads=True,
            )
            if data.empty:
                continue

            close = data["Close"] if "Close" in data.columns else data.get(("Close",))
            if close is None or (hasattr(close, "empty") and close.empty):
                continue

            if isinstance(close, pd.Series):
                close = close.to_frame(name=batch[0])

            for ticker in batch:
                if ticker not in close.columns:
                    continue
                series = close[ticker].dropna()
                if series.empty:
                    continue
                for year in range(2014, 2026):
                    year_data = series[series.index.year == year]
                    if year_data.empty:
                        continue
                    dec = year_data[year_data.index.month == 12]
                    price = float(dec.iloc[-1]) if not dec.empty else float(year_data.iloc[-1])
                    all_rows.append({"ticker": ticker, "fiscal_year": year, "close_price": price})
        except Exception as e:
            print(f"  Batch {batch_idx + 1}: error — {e}")

        if (batch_idx + 1) % 10 == 0 or batch_idx == len(batches) - 1:
            print(f"  Batch {batch_idx + 1}/{len(batches)}: {len(all_rows):,} new prices")
        time.sleep(delay)

    if not all_rows:
        print("  No additional prices fetched")
        return df

    new_prices = pd.DataFrame(all_rows)
    print(f"  New prices: {len(new_prices):,} ticker-years, {new_prices['ticker'].nunique()} tickers")

    # Merge into panel via vectorized join
    before = df["close_price"].notna().sum()
    df = df.merge(
        new_prices.rename(columns={"close_price": "_new_price"}),
        on=["ticker", "fiscal_year"],
        how="left",
    )
    df["close_price"] = df["close_price"].fillna(df["_new_price"])
    df.drop(columns=["_new_price"], inplace=True)

    after = df["close_price"].notna().sum()
    print(f"  Price coverage: {before:,} -> {after:,} (+{after - before:,})")

    # Update prices parquet
    if PRICES_PATH.exists():
        existing = pd.read_parquet(PRICES_PATH)
        combined = pd.concat([existing, new_prices]).drop_duplicates(
            subset=["ticker", "fiscal_year"], keep="last"
        )
        combined.to_parquet(PRICES_PATH, index=False)
        print(f"  Updated {PRICES_PATH.name}: {len(combined):,} total price-years")

    return df


def run():
    print("=" * 60)
    print("L01d: Enhance Graham Panel")
    print("=" * 60)

    df = pd.read_parquet(BASE_PATH)
    print(f"\nBase panel: {len(df):,} records, {df['cik'].nunique():,} companies, {len(df.columns)} cols")

    # 1. Backfill revenue
    print(f"\n{'─' * 60}")
    df = backfill_revenue(df)

    # 2. Compute EPS
    print(f"\n{'─' * 60}")
    df = compute_eps(df)

    # 3. Extract additional XBRL concepts
    print(f"\n{'─' * 60}")
    all_ciks = set(df["cik"].unique())
    additional = extract_additional_concepts(all_ciks)
    if not additional.empty:
        new_cols = [c for c in additional.columns if c not in ("cik", "year") and c not in df.columns]
        if new_cols:
            df = df.merge(
                additional[["cik", "year"] + new_cols],
                left_on=["cik", "fiscal_year"],
                right_on=["cik", "year"],
                how="left",
            )
            if "year" in df.columns and "fiscal_year" in df.columns:
                df.drop(columns=["year"], inplace=True, errors="ignore")
            print(f"  Added {len(new_cols)} new columns: {new_cols}")

    # 4. Compute derived ratios (after backfills)
    print(f"\n{'─' * 60}")
    df = compute_derived_ratios(df)

    # 5. Expand price coverage
    print(f"\n{'─' * 60}")
    df = expand_price_coverage(df)

    # Save
    print(f"\n{'=' * 60}")
    df.to_parquet(BASE_PATH, index=False)
    print(f"Saved enhanced panel: {BASE_PATH}")
    print(f"  Records: {len(df):,}")
    print(f"  Columns: {len(df.columns)}")

    # Summary
    print(f"\n  Coverage summary (top columns by fill rate):")
    for col in sorted(df.columns):
        cov = df[col].notna().mean() * 100
        if cov > 0:
            bar = "█" * int(cov / 5)
            print(f"    {col:35s} {cov:5.1f}% {bar}")


if __name__ == "__main__":
    run()
