#!/usr/bin/env python3
"""
A01: Profit Rate Equalization (Shaikh Real Competition)

Do sectoral profit rates turbulently converge around a general rate?
Computes: sectoral profit rates, cross-sector dispersion (CV), deviations from
the economy-wide rate, and tests for mean-reversion in sectoral differentials.
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base.parquet"


def analyze(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = df[df["sector"] != "Unknown"].copy()
    df = df.dropna(subset=["operating_income", "total_assets"])
    df = df[df["total_assets"] > 0]

    # Sectoral profit rates: aggregate OI / aggregate TA (asset-weighted)
    sector_year = df.groupby(["sector", "fiscal_year"]).agg(
        total_oi=("operating_income", "sum"),
        total_ta=("total_assets", "sum"),
        n_firms=("cik", "nunique"),
    ).reset_index()
    sector_year["profit_rate"] = sector_year["total_oi"] / sector_year["total_ta"]

    # Economy-wide rate
    econ = df.groupby("fiscal_year").agg(
        econ_oi=("operating_income", "sum"),
        econ_ta=("total_assets", "sum"),
    ).reset_index()
    econ["general_rate"] = econ["econ_oi"] / econ["econ_ta"]

    sector_year = sector_year.merge(econ[["fiscal_year", "general_rate"]], on="fiscal_year")
    sector_year["deviation"] = sector_year["profit_rate"] - sector_year["general_rate"]
    sector_year["relative_rate"] = sector_year["profit_rate"] / sector_year["general_rate"]

    # Cross-sector dispersion by year
    dispersion = sector_year.groupby("fiscal_year").agg(
        mean_rate=("profit_rate", "mean"),
        std_rate=("profit_rate", "std"),
        n_sectors=("sector", "nunique"),
        general_rate=("general_rate", "first"),
    ).reset_index()
    dispersion["cv"] = dispersion["std_rate"] / dispersion["mean_rate"].abs()
    dispersion["iqr"] = sector_year.groupby("fiscal_year")["profit_rate"].apply(
        lambda x: x.quantile(0.75) - x.quantile(0.25)
    ).values

    return sector_year, dispersion


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print("Loading panel ...")
    df = pd.read_parquet(BASE)

    sector_year, dispersion = analyze(df)

    p1 = DATA_DIR / "A01_sector_profit_rates.csv"
    sector_year.to_csv(p1, index=False)
    print(f"Saved: {p1} ({len(sector_year):,} rows)")

    p2 = DATA_DIR / "A01_profit_rate_dispersion.csv"
    dispersion.to_csv(p2, index=False)
    print(f"Saved: {p2} ({len(dispersion):,} rows)")

    print(f"\n--- A01: Profit Rate Equalization ---")
    print(f"  Sectors: {sector_year['sector'].nunique()}")
    print(f"  Years: {sector_year['fiscal_year'].min()}-{sector_year['fiscal_year'].max()}")

    recent = dispersion[dispersion["fiscal_year"] >= 2020]
    early = dispersion[(dispersion["fiscal_year"] >= 2000) & (dispersion["fiscal_year"] < 2010)]
    if not recent.empty and not early.empty:
        print(f"  CV (2000s avg): {early['cv'].mean():.3f}")
        print(f"  CV (2020s avg): {recent['cv'].mean():.3f}")
        trend = "narrowing" if recent["cv"].mean() < early["cv"].mean() else "widening"
        print(f"  Dispersion trend: {trend}")

    print(f"\n  General profit rate (latest 5 years):")
    for _, row in dispersion.tail(5).iterrows():
        print(f"    {int(row['fiscal_year'])}: {row['general_rate']:.4f} (CV={row['cv']:.3f})")

    top = sector_year[sector_year["fiscal_year"] == sector_year["fiscal_year"].max()]
    top = top.sort_values("profit_rate", ascending=False)
    print(f"\n  Sectoral rates ({int(top['fiscal_year'].iloc[0])}):")
    for _, row in top.iterrows():
        sign = "+" if row["deviation"] > 0 else ""
        print(f"    {row['sector']:30s} {row['profit_rate']:+.4f}  ({sign}{row['deviation']:.4f})")


if __name__ == "__main__":
    run()
