#!/usr/bin/env python3
"""
K01: SIC 4-digit industry-level panel.

Aggregates firm data to industry × year with HHI, CR4, entry/exit.
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base_clean.parquet"
MIN_YEAR = 2008
MIN_FIRMS = 5


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    df = df[df["fiscal_year"] >= MIN_YEAR].copy()
    df = df.dropna(subset=["sic_code", "total_assets"])
    df = df[df["total_assets"] > 0]
    df["sic_code"] = df["sic_code"].astype(int)
    print(f"Loaded {len(df):,} rows, {df['sic_code'].nunique()} SIC codes")

    # Track firm presence for entry/exit
    firm_years = df.groupby("cik")["fiscal_year"].agg(["min", "max"]).reset_index()
    firm_years.columns = ["cik", "entry_year", "exit_year"]
    df = df.merge(firm_years, on="cik", how="left")

    results = []
    for (sic, year), grp in df.groupby(["sic_code", "fiscal_year"]):
        n = grp["cik"].nunique()
        if n < MIN_FIRMS:
            continue

        rev = grp["revenue"].fillna(0)
        total_rev = rev.sum()
        ta = grp["total_assets"]
        total_ta = ta.sum()

        # HHI and CR4 (revenue-based)
        if total_rev > 0:
            shares = rev / total_rev
            hhi = (shares ** 2).sum()
            cr4 = shares.nlargest(4).sum()
        else:
            hhi = np.nan
            cr4 = np.nan

        # Profit metrics
        roa_vals = grp["roa"].dropna()
        w = ta / total_ta if total_ta > 0 else ta * 0

        # Entry/exit
        entrants = (grp["entry_year"] == year).sum()
        exiters_prev = df[(df["sic_code"] == sic) & (df["exit_year"] == year - 1)]["cik"].nunique()

        # Investment
        capex = grp["capital_expenditures"].fillna(0).abs()
        buybacks = grp["buyback_amount"].fillna(0).abs()

        results.append({
            "sic_code": sic,
            "fiscal_year": year,
            "n_firms": n,
            "total_assets": total_ta,
            "total_revenue": total_rev,
            "total_net_income": grp["net_income"].fillna(0).sum(),
            "hhi_revenue": round(hhi, 6) if pd.notna(hhi) else np.nan,
            "cr4_revenue": round(cr4, 4) if pd.notna(cr4) else np.nan,
            "median_roa": roa_vals.median() if len(roa_vals) > 0 else np.nan,
            "weighted_roa": (grp["roa"].fillna(0) * w).sum(),
            "roa_std": roa_vals.std() if len(roa_vals) > 2 else np.nan,
            "roa_iqr": roa_vals.quantile(0.75) - roa_vals.quantile(0.25) if len(roa_vals) > 4 else np.nan,
            "median_inv_rate": (capex / ta.where(ta > 0)).median(),
            "agg_inv_rate": capex.sum() / total_ta if total_ta > 0 else np.nan,
            "total_buybacks": buybacks.sum(),
            "entry_count": entrants,
            "exit_count": exiters_prev,
            "sector": grp["sector"].mode().iloc[0] if len(grp["sector"].mode()) > 0 else "Unknown",
            "industry": grp["industry"].mode().iloc[0] if len(grp["industry"].mode()) > 0 else "Unknown",
        })

    ind_panel = pd.DataFrame(results)
    ind_panel.to_csv(DATA_DIR / "K01_industry_panel.csv", index=False)
    print(f"\nSaved: K01_industry_panel.csv ({len(ind_panel):,} industry-years)")
    print(f"  Unique industries: {ind_panel['sic_code'].nunique()}")
    print(f"  Years: {ind_panel['fiscal_year'].min()}-{ind_panel['fiscal_year'].max()}")

    # Summary
    summary = ind_panel.groupby("sic_code").agg(
        industry=("industry", "first"),
        mean_n_firms=("n_firms", "mean"),
        mean_hhi=("hhi_revenue", "mean"),
        mean_cr4=("cr4_revenue", "mean"),
        mean_roa=("median_roa", "mean"),
        years=("fiscal_year", "count"),
    ).reset_index().sort_values("mean_hhi", ascending=False)
    summary.to_csv(DATA_DIR / "K01_industry_summary.csv", index=False)

    print(f"\nMost concentrated industries:")
    for _, row in summary.head(10).iterrows():
        print(f"  SIC {int(row['sic_code'])}: {row['industry'][:35]:35s} HHI={row['mean_hhi']:.4f}, CR4={row['mean_cr4']:.2f}, {row['mean_n_firms']:.0f} firms")

    print(f"\nLeast concentrated:")
    for _, row in summary[summary["mean_n_firms"] >= 20].tail(5).iterrows():
        print(f"  SIC {int(row['sic_code'])}: {row['industry'][:35]:35s} HHI={row['mean_hhi']:.4f}, {row['mean_n_firms']:.0f} firms")


if __name__ == "__main__":
    run()
