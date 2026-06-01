#!/usr/bin/env python3
"""
F05: Cost of Debt vs Market — What firms pay vs what the market charges.

Analyzes credit spreads by size, credit quality, sector, and over time.
Tests whether large firms get cheaper debt and whether zombies pay more.
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
WACC_FILE = DATA_DIR / "F04_firm_wacc.csv"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base.parquet"
ZSCORE_FILE = Path(__file__).parent.parent / "S08" / "data" / "E03_altman_firm_scores.csv"


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    wacc = pd.read_csv(WACC_FILE, dtype={"cik": str})
    print(f"Loaded WACC: {len(wacc):,} rows")

    base = pd.read_parquet(BASE, columns=["cik", "fiscal_year", "revenue", "fed_funds_rate"])
    base["cik"] = base["cik"].astype(str)
    wacc = wacc.merge(base, on=["cik", "fiscal_year"], how="left")

    # Size quartiles
    wacc["size_q"] = wacc.groupby("fiscal_year")["revenue"].transform(
        lambda x: pd.qcut(x, 4, labels=["Q1_small", "Q2", "Q3", "Q4_large"], duplicates="drop")
    )

    # Z-score zones
    if ZSCORE_FILE.exists():
        zscores = pd.read_csv(ZSCORE_FILE, usecols=["cik", "fiscal_year", "z_zone"], dtype={"cik": str})
        wacc = wacc.merge(zscores, on=["cik", "fiscal_year"], how="left")
    else:
        wacc["z_zone"] = "unknown"

    rf = wacc["fed_funds_rate"] / 100

    results = []

    # By size quartile × year
    for (sq, yr), grp in wacc.dropna(subset=["implied_rd", "size_q"]).groupby(["size_q", "fiscal_year"]):
        spread = grp["credit_spread"].median()
        results.append({
            "group_type": "size_quartile", "group_value": str(sq),
            "fiscal_year": yr, "n_firms": grp["cik"].nunique(),
            "implied_rd_median": grp["implied_rd"].median(),
            "credit_spread_median": spread,
            "fed_funds": grp["fed_funds_rate"].iloc[0] / 100,
        })

    # By Z-score zone × year
    for (zz, yr), grp in wacc.dropna(subset=["implied_rd", "z_zone"]).groupby(["z_zone", "fiscal_year"]):
        results.append({
            "group_type": "z_zone", "group_value": str(zz),
            "fiscal_year": yr, "n_firms": grp["cik"].nunique(),
            "implied_rd_median": grp["implied_rd"].median(),
            "credit_spread_median": grp["credit_spread"].median(),
            "fed_funds": grp["fed_funds_rate"].iloc[0] / 100,
        })

    # By sector × year
    for (sec, yr), grp in wacc.dropna(subset=["implied_rd"]).groupby(["sector", "fiscal_year"]):
        results.append({
            "group_type": "sector", "group_value": sec,
            "fiscal_year": yr, "n_firms": grp["cik"].nunique(),
            "implied_rd_median": grp["implied_rd"].median(),
            "credit_spread_median": grp["credit_spread"].median(),
            "fed_funds": grp["fed_funds_rate"].iloc[0] / 100,
        })

    out = pd.DataFrame(results)
    path = DATA_DIR / "F05_debt_market.csv"
    out.to_csv(path, index=False)
    print(f"Saved: {path} ({len(out):,} rows)")

    # Rate pass-through regression
    firm_yr = wacc.dropna(subset=["implied_rd"]).copy()
    firm_yr = firm_yr.sort_values(["cik", "fiscal_year"])
    firm_yr["d_rd"] = firm_yr.groupby("cik")["implied_rd"].diff()
    firm_yr["d_ff"] = firm_yr.groupby("cik").apply(
        lambda g: g["fed_funds_rate"].diff() / 100
    ).reset_index(level=0, drop=True)
    clean = firm_yr.dropna(subset=["d_rd", "d_ff"])
    clean = clean[(clean["d_rd"].abs() < 0.10) & (clean["d_ff"].abs() < 0.05)]

    if len(clean) > 100:
        import statsmodels.api as sm
        X = sm.add_constant(clean["d_ff"])
        model = sm.OLS(clean["d_rd"], X).fit(cov_type="HC1")
        print(f"\n--- Rate Pass-Through ---")
        print(f"  β(Δfed_funds → Δimplied_rd) = {model.params['d_ff']:.3f} (p={model.pvalues['d_ff']:.4f})")
        print(f"  When fed funds rises 1%, firm rates rise {model.params['d_ff']*100:.1f} bps")
        print(f"  n = {int(model.nobs):,}, R² = {model.rsquared:.3f}")

    # Summary
    print(f"\n--- Credit Spread by Size (2020+) ---")
    recent_size = out[(out["group_type"] == "size_quartile") & (out["fiscal_year"] >= 2020)]
    for sq in ["Q1_small", "Q2", "Q3", "Q4_large"]:
        sub = recent_size[recent_size["group_value"] == sq]
        if not sub.empty:
            print(f"  {sq:12s}: Rd={sub['implied_rd_median'].median():.1%}  "
                  f"Spread={sub['credit_spread_median'].median():.1%}")

    print(f"\n--- Credit Spread by Z-Zone (2020+) ---")
    recent_z = out[(out["group_type"] == "z_zone") & (out["fiscal_year"] >= 2020)]
    for zz in ["safe", "gray", "distress"]:
        sub = recent_z[recent_z["group_value"] == zz]
        if not sub.empty:
            print(f"  {zz:12s}: Rd={sub['implied_rd_median'].median():.1%}  "
                  f"Spread={sub['credit_spread_median'].median():.1%}")


if __name__ == "__main__":
    run()
