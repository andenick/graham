#!/usr/bin/env python3
"""
L07h: Fetch monthly stock prices and compute proper rolling 60-month betas.

Monthly data gives much better β estimates than annual data (60 observations
per window vs 5).
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import yfinance as yf
except ImportError:
    raise ImportError("yfinance required: pip install yfinance")

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base.parquet"

BATCH_SIZE = 50
DELAY = 2.0
START_DATE = "2010-01-01"
END_DATE = "2026-02-01"
BETA_WINDOW = 60


def get_tickers() -> list[str]:
    df = pd.read_parquet(BASE, columns=["ticker"])
    tickers = df["ticker"].dropna().unique().tolist()
    tickers = [t for t in tickers if isinstance(t, str) and len(t) <= 6 and t.isalpha()]
    return sorted(set(tickers))


def fetch_monthly_prices(tickers: list[str]) -> pd.DataFrame:
    print(f"Fetching monthly prices for {len(tickers):,} tickers ...")
    all_rows = []
    batches = [tickers[i:i + BATCH_SIZE] for i in range(0, len(tickers), BATCH_SIZE)]

    for batch_idx, batch in enumerate(batches):
        try:
            data = yf.download(
                " ".join(batch), start=START_DATE, end=END_DATE,
                interval="1mo", auto_adjust=True, progress=False, threads=True,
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
                for date, price in series.items():
                    all_rows.append({
                        "ticker": ticker,
                        "date": date,
                        "year": date.year,
                        "month": date.month,
                        "close": float(price),
                    })
        except Exception as e:
            if (batch_idx + 1) % 20 == 0:
                print(f"  Batch {batch_idx + 1}: error — {type(e).__name__}")

        if (batch_idx + 1) % 20 == 0 or batch_idx == len(batches) - 1:
            print(f"  Batch {batch_idx + 1}/{len(batches)}: {len(all_rows):,} prices")
        time.sleep(DELAY)

    if not all_rows:
        return pd.DataFrame()

    prices = pd.DataFrame(all_rows)
    prices = prices.drop_duplicates(subset=["ticker", "year", "month"], keep="last")
    prices = prices.sort_values(["ticker", "date"])
    return prices


def compute_betas(prices: pd.DataFrame) -> pd.DataFrame:
    print("Computing monthly returns and rolling betas ...")

    prices["monthly_return"] = prices.groupby("ticker")["close"].pct_change()
    prices = prices.dropna(subset=["monthly_return"])
    prices = prices[prices["monthly_return"].between(-0.9, 10)]

    # Market return: equal-weighted average
    mkt = prices.groupby(["year", "month"])["monthly_return"].mean().reset_index()
    mkt.columns = ["year", "month", "market_return"]
    prices = prices.merge(mkt, on=["year", "month"], how="left")

    # Rolling 60-month β
    betas = []
    for ticker, grp in prices.groupby("ticker"):
        grp = grp.sort_values("date")
        if len(grp) < 24:
            continue

        returns = grp["monthly_return"].values
        market = grp["market_return"].values
        years = grp["year"].values
        months = grp["month"].values

        for i in range(BETA_WINDOW, len(grp)):
            window_r = returns[i - BETA_WINDOW:i]
            window_m = market[i - BETA_WINDOW:i]

            var_m = np.var(window_m)
            if var_m > 0:
                cov = np.cov(window_r, window_m)[0, 1]
                beta = np.clip(cov / var_m, -2, 5)
                if months[i] == 12 or i == len(grp) - 1:
                    betas.append({
                        "ticker": ticker,
                        "fiscal_year": int(years[i]),
                        "beta_60m": round(beta, 4),
                    })

    beta_df = pd.DataFrame(betas)
    beta_df = beta_df.drop_duplicates(subset=["ticker", "fiscal_year"], keep="last")
    print(f"  Betas computed: {len(beta_df):,} ticker-years, {beta_df['ticker'].nunique():,} tickers")
    return beta_df


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    tickers = get_tickers()
    print(f"Tickers to fetch: {len(tickers):,}")

    prices = fetch_monthly_prices(tickers)
    if prices.empty:
        print("No prices fetched.")
        return

    p1 = DATA_DIR / "monthly_prices.parquet"
    prices.to_parquet(p1, index=False)
    print(f"\nSaved: {p1} ({len(prices):,} rows, {prices['ticker'].nunique():,} tickers)")

    betas = compute_betas(prices)
    if not betas.empty:
        p2 = DATA_DIR / "firm_betas_monthly.parquet"
        betas.to_parquet(p2, index=False)
        print(f"Saved: {p2} ({len(betas):,} rows)")
        print(f"  β distribution: mean={betas['beta_60m'].mean():.2f}, "
              f"median={betas['beta_60m'].median():.2f}, "
              f"std={betas['beta_60m'].std():.2f}")


if __name__ == "__main__":
    run()
