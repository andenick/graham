#!/usr/bin/env python3
"""
F06: Marginal Efficiency of Capital — Keynes's MEC Schedule.

The MEC is the expected rate of return on new investment. When MEC > cost of
capital, firms should invest. The MEC schedule (sorted by return, cumulative
investment) is the demand curve for capital.
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base.parquet"
WACC_FILE = DATA_DIR / "F04_firm_wacc.csv"
MIN_YEAR = 2008


def compute_mec(df: pd.DataFrame, wacc_df: pd.DataFrame) -> pd.DataFrame:
    df = df[df["fiscal_year"] >= MIN_YEAR].copy()
    df = df.dropna(subset=["operating_income", "total_assets", "capital_expenditures"])
    df = df[df["total_assets"] > 0]

    # Average efficiency of capital (existing stock)
    df["aec"] = df["operating_income"] / df["total_assets"]

    # Incremental efficiency (marginal return on new capex)
    df = df.sort_values(["cik", "fiscal_year"])
    df["oi_change"] = df.groupby("cik")["operating_income"].diff()
    df["capex_abs"] = df["capital_expenditures"].abs()
    df["incremental_mec_1yr"] = df["oi_change"] / df["capex_abs"].where(df["capex_abs"] > 0)

    # 3-year change for smoother estimate
    df["oi_change_3yr"] = df.groupby("cik")["operating_income"].diff(3)
    capex_3yr = df.groupby("cik")["capex_abs"].transform(lambda x: x.rolling(3, min_periods=2).sum())
    df["incremental_mec_3yr"] = df["oi_change_3yr"] / capex_3yr.where(capex_3yr > 0)

    # Marginal revenue product of capital
    df["rev_change"] = df.groupby("cik")["revenue"].diff()
    df["ta_change"] = df.groupby("cik")["total_assets"].diff()
    df["mrpk"] = df["rev_change"] / df["ta_change"].where(df["ta_change"].abs() > 0)

    # Tobin's Q
    shares = df["shares_out_bs"].fillna(df["shares_outstanding"])
    mkt_cap = df["close_price"] * shares
    df["tobins_q"] = mkt_cap / df["total_assets"]

    # Merge WACC
    wacc_df = wacc_df[["cik", "fiscal_year", "wacc"]].copy()
    wacc_df["cik"] = wacc_df["cik"].astype(str)
    df["cik"] = df["cik"].astype(str)
    df = df.merge(wacc_df, on=["cik", "fiscal_year"], how="left")

    # MEC vs WACC gap
    df["mec_wacc_gap"] = df["aec"] - df["wacc"]
    df["should_invest"] = df["mec_wacc_gap"] > 0

    # Winsorize
    for col in ["aec", "incremental_mec_1yr", "incremental_mec_3yr", "mrpk", "tobins_q"]:
        lo, hi = df[col].quantile(0.01), df[col].quantile(0.99)
        df[col] = df[col].clip(lo, hi)

    return df


def build_mec_schedule(df: pd.DataFrame, year: int) -> pd.DataFrame:
    """Build the MEC schedule for a given year (Keynes's diagram)."""
    yr = df[df["fiscal_year"] == year].dropna(subset=["aec", "capex_abs"]).copy()
    yr = yr[yr["capex_abs"] > 0]
    yr = yr.sort_values("aec", ascending=False)
    yr["cumulative_capex_bn"] = yr["capex_abs"].cumsum() / 1e9
    yr["rank"] = range(1, len(yr) + 1)
    return yr[["fiscal_year", "cik", "sector", "aec", "wacc", "mec_wacc_gap",
               "capex_abs", "cumulative_capex_bn", "rank"]]


def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    valid = df[df["sector"] != "Unknown"]
    agg = valid.groupby("fiscal_year").agg(
        aec_median=("aec", "median"),
        aec_mean=("aec", lambda x: np.average(x.dropna(), weights=df.loc[x.index, "total_assets"].clip(1)) if len(x.dropna()) > 0 else np.nan),
        incremental_mec_median=("incremental_mec_1yr", "median"),
        incremental_mec_3yr_median=("incremental_mec_3yr", "median"),
        mrpk_median=("mrpk", "median"),
        tobins_q_median=("tobins_q", "median"),
        wacc_median=("wacc", "median"),
        mec_wacc_gap_median=("mec_wacc_gap", "median"),
        pct_should_invest=("should_invest", "mean"),
        n_firms=("cik", "nunique"),
    ).reset_index()
    return agg


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    print(f"Loaded {len(df):,} records")

    wacc_df = pd.read_csv(WACC_FILE, dtype={"cik": str}) if WACC_FILE.exists() else pd.DataFrame()

    result = compute_mec(df, wacc_df)

    # Firm-level output
    out_cols = ["cik", "fiscal_year", "sector", "aec", "incremental_mec_1yr",
                "incremental_mec_3yr", "mrpk", "tobins_q", "wacc", "mec_wacc_gap", "should_invest"]
    firm_out = result[out_cols].dropna(subset=["aec"])
    p1 = DATA_DIR / "F06_mec_schedule.csv"
    firm_out.to_csv(p1, index=False)
    print(f"Saved: {p1} ({len(firm_out):,} rows)")

    # Aggregate
    agg = aggregate(result)
    p2 = DATA_DIR / "F06_mec_aggregate.csv"
    agg.to_csv(p2, index=False)
    print(f"Saved: {p2} ({len(agg):,} rows)")

    # MEC schedules for key years
    for year in [2008, 2015, 2024]:
        schedule = build_mec_schedule(result, year)
        if not schedule.empty:
            p = DATA_DIR / f"F06_mec_curve_{year}.csv"
            schedule.to_csv(p, index=False)
            median_wacc = schedule["wacc"].median()
            above = (schedule["aec"] > schedule["wacc"]).sum() if schedule["wacc"].notna().any() else 0
            print(f"  MEC schedule {year}: {len(schedule):,} firms, "
                  f"total capex ${schedule['cumulative_capex_bn'].iloc[-1]:.0f}B, "
                  f"MEC > WACC: {above:,} ({above/len(schedule):.0%})")

    # Summary
    print(f"\n--- Marginal Efficiency of Capital ---")
    recent = agg[agg["fiscal_year"] >= 2008]
    for _, row in recent.iterrows():
        invest_pct = f"{row['pct_should_invest']:.0%}" if pd.notna(row["pct_should_invest"]) else "N/A"
        q = f"{row['tobins_q_median']:.2f}" if pd.notna(row["tobins_q_median"]) else "N/A"
        print(f"  {int(row['fiscal_year'])}: AEC={row['aec_median']:.3f}  "
              f"WACC={row['wacc_median']:.3f}  Gap={row['mec_wacc_gap_median']:+.3f}  "
              f"Q={q}  ShouldInvest={invest_pct}")

    # Sector MEC
    print(f"\n--- Sector AEC (2020+) ---")
    sector_aec = result[(result["fiscal_year"] >= 2020) & (result["sector"] != "Unknown")]
    sector_summary = sector_aec.groupby("sector").agg(
        aec=("aec", "median"),
        inc_mec=("incremental_mec_1yr", "median"),
        gap=("mec_wacc_gap", "median"),
    ).sort_values("aec", ascending=False)
    for sector, row in sector_summary.iterrows():
        gap_str = f"{row['gap']:+.3f}" if pd.notna(row["gap"]) else "N/A"
        print(f"  {sector:30s}  AEC={row['aec']:.3f}  IncMEC={row['inc_mec']:+.3f}  Gap={gap_str}")


if __name__ == "__main__":
    run()
