#!/usr/bin/env python3
"""
P01: Graham Defensive Investor Screen.

Applies Benjamin Graham's 7 criteria from The Intelligent Investor (Ch. 14).
Criteria 6 & 7 (P/E, P/B) are deferred until market price data is available.

Input: S01/data/graham_base.parquet (from L01)
Output: S01/data/defensive_screen.csv, S01/data/sector_summary.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
BASE_PATH = DATA_DIR / "graham_base.parquet"

MIN_REVENUE = 400_000_000
MIN_CURRENT_RATIO = 2.0
MIN_EPS_YEARS = 10
MIN_DIVIDEND_STREAK = 15  # Graham specifies 20yr; data starts 2007 (max streak=19), use 15yr
MIN_EPS_GROWTH_FRAC = 1 / 3
LATEST_YEAR_LOOKBACK = 10


def load_base() -> pd.DataFrame:
    print(f"Loading {BASE_PATH} ...")
    df = pd.read_parquet(BASE_PATH)
    print(f"  Records: {len(df):,}, Companies: {df['cik'].nunique():,}")
    return df


def _latest_year_snapshot(df: pd.DataFrame, latest_year: int) -> pd.DataFrame:
    """Get one row per company for the latest fiscal year, deduplicating."""
    latest = df[df["fiscal_year"] == latest_year].drop_duplicates(subset=["cik"], keep="last")
    return latest.set_index("cik")


def criterion_1_size(df: pd.DataFrame, latest_year: int) -> pd.Series:
    """Adequate size: most recent annual revenue > $400M."""
    latest = _latest_year_snapshot(df, latest_year)
    return latest["revenue"].fillna(0) >= MIN_REVENUE


def criterion_2_financial_condition(df: pd.DataFrame, latest_year: int) -> pd.Series:
    """Strong financial condition: current_ratio >= 2.0 in most recent year."""
    latest = _latest_year_snapshot(df, latest_year)
    return latest["current_ratio"].fillna(0) >= MIN_CURRENT_RATIO


def criterion_3_earnings_stability(df: pd.DataFrame, latest_year: int) -> pd.Series:
    """Earnings stability: positive EPS in each of the last 10 years."""
    window = df[
        (df["fiscal_year"] >= latest_year - MIN_EPS_YEARS + 1) &
        (df["fiscal_year"] <= latest_year)
    ]

    results = {}
    for cik, grp in window.groupby("cik"):
        eps = grp["eps_diluted"].dropna()
        if len(eps) >= MIN_EPS_YEARS and (eps > 0).all():
            results[cik] = True
        else:
            results[cik] = False

    return pd.Series(results)


def criterion_4_dividend_record(df: pd.DataFrame) -> pd.Series:
    """Dividend record: uninterrupted dividends for 20 years (or as long as data allows)."""
    if "div_streak" not in df.columns:
        return pd.Series(dtype=bool)

    div_info = df.drop_duplicates(subset=["cik"]).set_index("cik")
    streak = div_info["div_streak"].fillna(0)
    return streak >= MIN_DIVIDEND_STREAK


def criterion_5_earnings_growth(df: pd.DataFrame, latest_year: int) -> pd.Series:
    """Earnings growth: at least 1/3 increase in per-share EPS over 10 years.

    Uses 3-year averages at start and end to smooth cyclical effects,
    per Graham's recommendation.
    """
    start_years = range(latest_year - MIN_EPS_YEARS, latest_year - MIN_EPS_YEARS + 3)
    end_years = range(latest_year - 2, latest_year + 1)

    start_df = df[df["fiscal_year"].isin(start_years)]
    end_df = df[df["fiscal_year"].isin(end_years)]

    start_avg = start_df.groupby("cik")["eps_diluted"].mean()
    end_avg = end_df.groupby("cik")["eps_diluted"].mean()

    both = pd.DataFrame({"start": start_avg, "end": end_avg}).dropna()
    both = both[both["start"] > 0]

    growth = (both["end"] - both["start"]) / both["start"]
    return growth >= MIN_EPS_GROWTH_FRAC


def criterion_6_pe_ratio(df: pd.DataFrame, latest_year: int) -> pd.Series:
    """P/E ratio: current price < 15x average earnings of past 3 years."""
    latest = _latest_year_snapshot(df, latest_year)
    if "close_price" not in latest.columns:
        return pd.Series(dtype=bool)

    avg_3yr_years = range(latest_year - 2, latest_year + 1)
    avg_eps = df[df["fiscal_year"].isin(avg_3yr_years)].groupby("cik")["eps_diluted"].mean()

    pe = latest["close_price"] / avg_eps.reindex(latest.index)
    return (pe > 0) & (pe < 15)


def criterion_7_pb_ratio(df: pd.DataFrame, latest_year: int) -> pd.Series:
    """P/B ratio: price < 1.5x book value, AND P/E x P/B < 22.5."""
    latest = _latest_year_snapshot(df, latest_year)
    if "close_price" not in latest.columns:
        return pd.Series(dtype=bool)

    bvps = latest["stockholders_equity"] / latest["shares_out_bs"]
    bvps = bvps.where(bvps > 0)
    pb = latest["close_price"] / bvps

    avg_3yr_years = range(latest_year - 2, latest_year + 1)
    avg_eps = df[df["fiscal_year"].isin(avg_3yr_years)].groupby("cik")["eps_diluted"].mean()
    pe = latest["close_price"] / avg_eps.reindex(latest.index)

    pe_x_pb = pe * pb

    # Graham's dual test: P/B < 1.5 OR (P/E x P/B < 22.5 with both positive)
    return ((pb > 0) & (pb < 1.5)) | ((pe_x_pb > 0) & (pe_x_pb < 22.5))


def run_screen(df: pd.DataFrame) -> pd.DataFrame:
    """Run the full Graham defensive screen."""
    # Use the most recent year with broad coverage (>= 3000 companies)
    # FY2025 is typically incomplete mid-year; FY2024 has full coverage
    year_counts = df["fiscal_year"].value_counts().sort_index()
    well_covered = year_counts[year_counts >= 3000].index
    if len(well_covered) > 0:
        latest_year = int(well_covered.max())
    else:
        recent = year_counts[year_counts >= 100].index
        latest_year = int(recent.max()) if len(recent) > 0 else int(df["fiscal_year"].max())
    print(f"Screening as of fiscal year {latest_year} ({year_counts.get(latest_year, 0):,} companies reporting)")

    all_ciks = df["cik"].unique()
    results = pd.DataFrame({"cik": all_ciks}).set_index("cik")

    print("  Criterion 1: Adequate size ...")
    c1 = criterion_1_size(df, latest_year)
    results["c1_size"] = c1.reindex(results.index).fillna(False)
    print(f"    Pass: {results['c1_size'].sum():,} / {len(results):,}")

    print("  Criterion 2: Financial condition ...")
    c2 = criterion_2_financial_condition(df, latest_year)
    results["c2_current_ratio"] = c2.reindex(results.index).fillna(False)
    print(f"    Pass: {results['c2_current_ratio'].sum():,} / {len(results):,}")

    print("  Criterion 3: Earnings stability ...")
    c3 = criterion_3_earnings_stability(df, latest_year)
    results["c3_eps_stable"] = c3.reindex(results.index).fillna(False)
    print(f"    Pass: {results['c3_eps_stable'].sum():,} / {len(results):,}")

    print("  Criterion 4: Dividend record ...")
    c4 = criterion_4_dividend_record(df)
    if c4.empty:
        results["c4_dividends"] = False
        print("    SKIPPED — no dividend data available")
    else:
        results["c4_dividends"] = c4.reindex(results.index).fillna(False)
        print(f"    Pass: {results['c4_dividends'].sum():,} / {len(results):,}")

    print("  Criterion 5: Earnings growth ...")
    c5 = criterion_5_earnings_growth(df, latest_year)
    results["c5_eps_growth"] = c5.reindex(results.index).fillna(False)
    print(f"    Pass: {results['c5_eps_growth'].sum():,} / {len(results):,}")

    has_prices = "close_price" in df.columns and df["close_price"].notna().any()

    if has_prices:
        print("  Criterion 6: P/E ratio ...")
        c6 = criterion_6_pe_ratio(df, latest_year)
        results["c6_pe_ratio"] = c6.reindex(results.index).fillna(False)
        print(f"    Pass: {results['c6_pe_ratio'].sum():,} / {len(results):,}")

        print("  Criterion 7: P/B ratio ...")
        c7 = criterion_7_pb_ratio(df, latest_year)
        results["c7_pb_ratio"] = c7.reindex(results.index).fillna(False)
        print(f"    Pass: {results['c7_pb_ratio'].sum():,} / {len(results):,}")

        active_cols = ["c1_size", "c2_current_ratio", "c3_eps_stable",
                       "c4_dividends", "c5_eps_growth", "c6_pe_ratio", "c7_pb_ratio"]
        results["score"] = results[active_cols].sum(axis=1).astype(int)
        results["max_possible"] = 7
    else:
        results["c6_pe_ratio"] = np.nan
        results["c7_pb_ratio"] = np.nan
        print("  Criterion 6: P/E ratio — DEFERRED (no price data)")
        print("  Criterion 7: P/B ratio — DEFERRED (no price data)")

        active_cols = ["c1_size", "c2_current_ratio", "c3_eps_stable",
                       "c4_dividends", "c5_eps_growth"]
        results["score"] = results[active_cols].sum(axis=1).astype(int)
        results["max_possible"] = 5

    info_cols = ["cik", "company_name", "revenue", "current_ratio", "eps_diluted",
                  "net_income", "total_assets", "stockholders_equity"]
    if "close_price" in df.columns:
        info_cols.append("close_price")
    if "shares_out_bs" in df.columns:
        info_cols.append("shares_out_bs")
    info_cols = [c for c in info_cols if c in df.columns]
    latest_info = df[df["fiscal_year"] == latest_year][info_cols].drop_duplicates(
        subset=["cik"], keep="last"
    ).set_index("cik")

    if "ticker" in df.columns:
        tickers = df.drop_duplicates(subset=["cik"])[["cik", "ticker"]].set_index("cik")
        results = results.join(tickers)
    if "sector" in df.columns:
        sectors = df.drop_duplicates(subset=["cik"])[["cik", "sector", "industry"]].set_index("cik")
        results = results.join(sectors)

    results = results.join(latest_info)

    results = results.sort_values("score", ascending=False)

    return results.reset_index()


def sector_summary(screen: pd.DataFrame) -> pd.DataFrame:
    """Aggregate pass rates by sector."""
    if "sector" not in screen.columns:
        return pd.DataFrame()

    active_cols = ["c1_size", "c2_current_ratio", "c3_eps_stable",
                   "c4_dividends", "c5_eps_growth"]

    agg = screen.groupby("sector").agg(
        companies=("cik", "count"),
        avg_score=("score", "mean"),
        perfect_5=("score", lambda x: (x == 5).sum()),
        **{f"{c}_pct": (c, "mean") for c in active_cols}
    ).sort_values("avg_score", ascending=False)

    for c in active_cols:
        col = f"{c}_pct"
        if col in agg.columns:
            agg[col] = (agg[col] * 100).round(1)

    return agg.reset_index()


def run() -> None:
    """Execute P01: screen and save results."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    df = load_base()
    screen = run_screen(df)

    screen_path = DATA_DIR / "defensive_screen.csv"
    screen.to_csv(screen_path, index=False)
    print(f"\nSaved: {screen_path}")

    print(f"\n--- Defensive Screen Summary ---")
    print(f"  Total companies screened: {len(screen):,}")
    for s in range(6):
        count = (screen["score"] == s).sum()
        if count > 0:
            print(f"  Score {s}/5: {count:,} companies")

    top = screen[screen["score"] >= 4].head(20)
    if not top.empty:
        print(f"\n--- Top Companies (score >= 4) ---")
        display_cols = ["ticker", "company_name", "sector", "score",
                        "revenue", "current_ratio", "eps_diluted"]
        display_cols = [c for c in display_cols if c in top.columns]
        print(top[display_cols].to_string(index=False))

    sec = sector_summary(screen)
    if not sec.empty:
        sec_path = DATA_DIR / "sector_summary.csv"
        sec.to_csv(sec_path, index=False)
        print(f"\nSaved: {sec_path}")
        print(f"\n--- Sector Summary ---")
        print(sec[["sector", "companies", "avg_score", "perfect_5"]].to_string(index=False))


if __name__ == "__main__":
    run()
