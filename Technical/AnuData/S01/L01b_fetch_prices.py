#!/usr/bin/env python3
"""
L01b: Fetch annual closing prices for Graham Securities Analysis.

Dual source:
  1. yfinance — historical annual prices (2014-2025) for all tickers with SEC data
  2. Finnhub — current-year quotes + sector enrichment (optional)

Output: S01/data/annual_prices.parquet (ticker, fiscal_year, close_price)
Re-run L01 after this to merge prices into graham_base.parquet.
"""

import time
from pathlib import Path

import pandas as pd

try:
    import yfinance as yf
except ImportError:
    raise ImportError("yfinance required: pip install yfinance")

DATA_DIR = Path(__file__).parent / "data"
BASE_PATH = DATA_DIR / "graham_base.parquet"
OUTPUT_PATH = DATA_DIR / "annual_prices.parquet"

START_YEAR = 2014
END_YEAR = 2025
BATCH_SIZE = 50
DELAY_BETWEEN_BATCHES = 2.0


def get_tickers_from_base() -> list[str]:
    """Get unique tickers from the graham_base dataset."""
    df = pd.read_parquet(BASE_PATH, columns=["ticker"])
    tickers = df["ticker"].dropna().unique().tolist()
    tickers = [t for t in tickers if isinstance(t, str) and len(t) <= 6 and t.isalpha()]
    print(f"Unique tickers with data: {len(tickers):,}")
    return sorted(tickers)


def fetch_annual_prices_yfinance(tickers: list[str]) -> pd.DataFrame:
    """Fetch year-end closing prices from yfinance in batches."""
    print(f"Fetching annual prices for {len(tickers):,} tickers ({START_YEAR}-{END_YEAR}) ...")

    all_rows = []
    failed_tickers = []
    batches = [tickers[i:i + BATCH_SIZE] for i in range(0, len(tickers), BATCH_SIZE)]

    for batch_idx, batch in enumerate(batches):
        batch_str = " ".join(batch)
        try:
            data = yf.download(
                batch_str,
                start=f"{START_YEAR}-01-01",
                end=f"{END_YEAR + 1}-01-15",
                interval="1mo",
                auto_adjust=True,
                progress=False,
                threads=True,
            )

            if data.empty:
                failed_tickers.extend(batch)
                continue

            close = data["Close"] if "Close" in data.columns else data.get(("Close",))
            if close is None or (hasattr(close, 'empty') and close.empty):
                failed_tickers.extend(batch)
                continue

            if isinstance(close, pd.Series):
                close = close.to_frame(name=batch[0])

            for ticker in batch:
                if ticker not in close.columns:
                    failed_tickers.append(ticker)
                    continue

                series = close[ticker].dropna()
                if series.empty:
                    failed_tickers.append(ticker)
                    continue

                for year in range(START_YEAR, END_YEAR + 1):
                    year_data = series[series.index.year == year]
                    if year_data.empty:
                        continue
                    dec = year_data[year_data.index.month == 12]
                    if not dec.empty:
                        price = dec.iloc[-1]
                    else:
                        price = year_data.iloc[-1]

                    all_rows.append({
                        "ticker": ticker,
                        "fiscal_year": year,
                        "close_price": float(price),
                    })

        except Exception as e:
            print(f"  Batch {batch_idx + 1}: error — {e}")
            failed_tickers.extend(batch)

        if (batch_idx + 1) % 10 == 0 or batch_idx == len(batches) - 1:
            print(f"  Batch {batch_idx + 1}/{len(batches)}: {len(all_rows):,} prices collected")

        time.sleep(DELAY_BETWEEN_BATCHES)

    if failed_tickers:
        print(f"  Failed/missing tickers: {len(failed_tickers):,}")

    if not all_rows:
        print("  WARNING: No prices fetched")
        return pd.DataFrame()

    prices = pd.DataFrame(all_rows)
    prices = prices.drop_duplicates(subset=["ticker", "fiscal_year"], keep="last")
    print(f"\nPrices collected: {len(prices):,} ticker-years, {prices['ticker'].nunique():,} tickers")
    print(f"  Year range: {prices['fiscal_year'].min()} - {prices['fiscal_year'].max()}")

    return prices


def run():
    """Execute L01b: fetch prices, save parquet."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    tickers = get_tickers_from_base()
    prices = fetch_annual_prices_yfinance(tickers)

    if prices.empty:
        print("No prices to save.")
        return

    prices.to_parquet(OUTPUT_PATH, index=False)
    print(f"\nSaved: {OUTPUT_PATH} ({OUTPUT_PATH.stat().st_size / 1024:.1f} KB)")
    print(f"\nNext step: re-run L01 (with --fast) to merge prices into graham_base.parquet")


if __name__ == "__main__":
    run()
