#!/usr/bin/env python3
"""
P02: Graham Number Valuation.

Graham Number = sqrt(22.5 x EPS x BVPS)
Margin of Safety = (Graham Number - Price) / Price

Input: S01/data/graham_base.parquet (from L01)
Output: S02/data/graham_numbers.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
BASE_PATH = Path(__file__).parent.parent / "S01" / "data" / "graham_base.parquet"


def compute_graham_numbers(df: pd.DataFrame) -> pd.DataFrame:
    """Compute Graham Number and margin of safety for all qualifying companies."""
    # Use most recent well-covered year
    year_counts = df["fiscal_year"].value_counts().sort_index()
    well_covered = year_counts[year_counts >= 3000].index
    latest_year = int(well_covered.max()) if len(well_covered) > 0 else int(df["fiscal_year"].max())
    print(f"Computing Graham Numbers for fiscal year {latest_year}")

    latest = df[df["fiscal_year"] == latest_year].drop_duplicates(subset=["cik"], keep="last").copy()
    print(f"  Companies in year: {len(latest):,}")

    # BVPS = stockholders_equity / shares_outstanding
    has_equity = latest["stockholders_equity"].notna() & (latest["stockholders_equity"] > 0)
    has_shares = latest["shares_out_bs"].notna() & (latest["shares_out_bs"] > 0)
    latest["bvps"] = np.where(
        has_equity & has_shares,
        latest["stockholders_equity"] / latest["shares_out_bs"],
        np.nan
    )

    # 3-year average EPS
    avg_years = range(latest_year - 2, latest_year + 1)
    avg_eps = df[df["fiscal_year"].isin(avg_years)].groupby("cik")["eps_diluted"].mean()
    latest = latest.set_index("cik")
    latest["avg_eps_3yr"] = avg_eps

    # Graham Number = sqrt(22.5 * EPS * BVPS) — only when both are positive
    valid = (latest["avg_eps_3yr"] > 0) & (latest["bvps"] > 0)
    latest["graham_number"] = np.where(
        valid,
        np.sqrt(22.5 * latest["avg_eps_3yr"] * latest["bvps"]),
        np.nan
    )

    gn_count = latest["graham_number"].notna().sum()
    print(f"  Graham Numbers computed: {gn_count:,}")

    # Margin of safety (requires price data)
    if "close_price" in latest.columns:
        has_price = latest["close_price"].notna() & (latest["close_price"] > 0)
        has_gn = latest["graham_number"].notna()
        latest["margin_of_safety"] = np.where(
            has_price & has_gn,
            (latest["graham_number"] - latest["close_price"]) / latest["close_price"],
            np.nan
        )
        mos_count = latest["margin_of_safety"].notna().sum()
        undervalued = (latest["margin_of_safety"] > 0).sum()
        print(f"  Margin of safety computed: {mos_count:,}")
        print(f"  Undervalued (GN > price): {undervalued:,}")
    else:
        latest["margin_of_safety"] = np.nan
        print("  No price data — margin of safety not computed")

    # P/E and P/B
    latest["pe_ratio"] = np.where(
        latest["avg_eps_3yr"] > 0,
        latest.get("close_price", np.nan) / latest["avg_eps_3yr"],
        np.nan
    )
    latest["pb_ratio"] = np.where(
        latest["bvps"] > 0,
        latest.get("close_price", np.nan) / latest["bvps"],
        np.nan
    )

    output_cols = ["ticker", "company_name", "sector", "industry",
                   "revenue", "net_income", "eps_diluted", "avg_eps_3yr",
                   "stockholders_equity", "shares_out_bs", "bvps",
                   "close_price", "graham_number", "margin_of_safety",
                   "pe_ratio", "pb_ratio", "total_assets", "current_ratio"]
    output_cols = [c for c in output_cols if c in latest.columns]

    result = latest[output_cols].copy()
    result = result.sort_values("margin_of_safety", ascending=False, na_position="last")

    return result.reset_index()


def run():
    """Execute P02: compute Graham Numbers and save."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Loading {BASE_PATH} ...")
    df = pd.read_parquet(BASE_PATH)
    print(f"  Records: {len(df):,}, Companies: {df['cik'].nunique():,}")

    result = compute_graham_numbers(df)

    out_path = DATA_DIR / "graham_numbers.csv"
    result.to_csv(out_path, index=False)
    print(f"\nSaved: {out_path}")

    # Summary
    valid = result[result["graham_number"].notna()]
    print(f"\n--- Graham Number Summary ---")
    print(f"  Companies with Graham Number: {len(valid):,}")
    print(f"  Median Graham Number: ${valid['graham_number'].median():.2f}")
    print(f"  Mean Graham Number: ${valid['graham_number'].mean():.2f}")

    if "margin_of_safety" in result.columns:
        mos = result[result["margin_of_safety"].notna()]
        if not mos.empty:
            undervalued = mos[mos["margin_of_safety"] > 0]
            print(f"\n  Companies with margin of safety: {len(mos):,}")
            print(f"  Undervalued (GN > price): {len(undervalued):,} ({len(undervalued)/len(mos)*100:.1f}%)")
            print(f"  Median margin of safety: {mos['margin_of_safety'].median():.1%}")

            top = undervalued.head(20)
            if not top.empty:
                print(f"\n--- Top 20 Most Undervalued (by margin of safety) ---")
                display_cols = ["ticker", "company_name", "sector", "close_price",
                                "graham_number", "margin_of_safety", "pe_ratio", "pb_ratio"]
                display_cols = [c for c in display_cols if c in top.columns]
                pd.set_option("display.max_colwidth", 30)
                print(top[display_cols].to_string(index=False))


if __name__ == "__main__":
    run()
