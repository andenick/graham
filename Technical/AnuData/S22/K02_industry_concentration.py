#!/usr/bin/env python3
"""
K02: Industry-level concentration dynamics.

Concentration trends, entry/exit rates, SCP test, Olley-Pakes reallocation.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

DATA_DIR = Path(__file__).parent / "data"
IND_PANEL = DATA_DIR / "K01_industry_panel.csv"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base_clean.parquet"
MIN_YEARS = 8


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ind = pd.read_csv(IND_PANEL)
    print(f"Loaded industry panel: {len(ind):,} industry-years, {ind['sic_code'].nunique()} industries")

    # --- Concentration Trends ---
    print("\n=== Concentration Trends ===")
    trend_results = []
    for sic, grp in ind.groupby("sic_code"):
        grp = grp.sort_values("fiscal_year")
        if len(grp) < MIN_YEARS or grp["hhi_revenue"].isna().all():
            continue
        hhi = grp["hhi_revenue"].dropna()
        if len(hhi) < MIN_YEARS:
            continue
        X = sm.add_constant(hhi.index.to_series().reset_index(drop=True))
        try:
            model = sm.OLS(hhi.values, X).fit()
            slope = model.params[1]
            trend_results.append({
                "sic_code": sic,
                "industry": grp["industry"].iloc[0],
                "hhi_trend_coeff": round(slope, 6),
                "hhi_trend_pvalue": round(model.pvalues[1], 4),
                "hhi_start": round(hhi.iloc[0], 4),
                "hhi_end": round(hhi.iloc[-1], 4),
                "hhi_change": round(hhi.iloc[-1] - hhi.iloc[0], 4),
                "n_years": len(hhi),
                "trend": "increasing" if slope > 0.001 and model.pvalues[1] < 0.1 else
                         ("decreasing" if slope < -0.001 and model.pvalues[1] < 0.1 else "stable"),
            })
        except Exception:
            pass

    trends_df = pd.DataFrame(trend_results)
    trends_df.to_csv(DATA_DIR / "K02_concentration_trends.csv", index=False)
    print(f"Saved: K02_concentration_trends.csv ({len(trends_df)} industries)")

    if not trends_df.empty and "trend" in trends_df.columns:
        trend_counts = trends_df["trend"].value_counts()
        for t, n in trend_counts.items():
            print(f"  {t}: {n} industries ({n/len(trends_df)*100:.1f}%)")
    else:
        print("  No trends computed (need ≥8 years of HHI data per industry)")

    # --- Entry/Exit Dynamics ---
    print("\n=== Entry/Exit Dynamics ===")
    ind["entry_rate"] = ind["entry_count"] / ind["n_firms"].where(ind["n_firms"] > 0)
    ind["exit_rate"] = ind["exit_count"] / ind["n_firms"].where(ind["n_firms"] > 0)
    ind["net_entry"] = ind["entry_count"] - ind["exit_count"]

    entry_exit = ind.groupby("sic_code").agg(
        industry=("industry", "first"),
        mean_entry_rate=("entry_rate", "mean"),
        mean_exit_rate=("exit_rate", "mean"),
        mean_net_entry=("net_entry", "mean"),
        mean_hhi=("hhi_revenue", "mean"),
        mean_n_firms=("n_firms", "mean"),
    ).reset_index()
    entry_exit = entry_exit.dropna(subset=["mean_hhi"])

    # Test: do concentrated industries have lower entry?
    if len(entry_exit) > 30:
        X = sm.add_constant(entry_exit["mean_hhi"])
        model = sm.OLS(entry_exit["mean_entry_rate"].fillna(0), X).fit()
        print(f"  HHI → Entry rate: β={model.params.iloc[1]:.4f}, p={model.pvalues.iloc[1]:.4f}")
        if model.params.iloc[1] < 0 and model.pvalues.iloc[1] < 0.05:
            print(f"  → CONFIRMED: concentrated industries have lower entry (barriers)")

    entry_exit.to_csv(DATA_DIR / "K02_entry_exit.csv", index=False)

    # --- SCP Test ---
    print("\n=== Structure-Conduct-Performance Test ===")
    scp_data = ind.dropna(subset=["hhi_revenue", "median_roa"])
    if len(scp_data) > 100:
        year_dummies = pd.get_dummies(scp_data["fiscal_year"], prefix="yr", drop_first=True).astype(float)
        X = pd.concat([
            scp_data[["hhi_revenue", "n_firms"]].reset_index(drop=True),
            year_dummies.reset_index(drop=True),
        ], axis=1)
        X = sm.add_constant(X)
        model = sm.OLS(scp_data["median_roa"].reset_index(drop=True), X).fit(cov_type="HC1")
        print(f"  β(HHI → ROA) = {model.params['hhi_revenue']:.4f} (p={model.pvalues['hhi_revenue']:.4f})")
        if model.params["hhi_revenue"] > 0 and model.pvalues["hhi_revenue"] < 0.05:
            print(f"  → SCP CONFIRMED: concentration predicts higher profits")
        else:
            print(f"  → SCP NOT CONFIRMED")

    # --- Olley-Pakes Reallocation ---
    print("\n=== Olley-Pakes Reallocation ===")
    df = pd.read_parquet(BASE)
    df = df[(df["fiscal_year"] >= 2008) & df["sic_code"].notna() & df["roa"].notna()].copy()
    df = df.dropna(subset=["total_assets", "revenue"])
    df = df[df["total_assets"] > 0]

    op_results = []
    for (sic, year), grp in df.groupby(["sic_code", "fiscal_year"]):
        if len(grp) < 10:
            continue
        rev = grp["revenue"].fillna(0)
        total_rev = rev.sum()
        if total_rev <= 0:
            continue

        shares = rev / total_rev
        roa = grp["roa"].fillna(0)

        mean_roa = roa.mean()
        mean_share = shares.mean()
        covariance = ((shares - mean_share) * (roa - mean_roa)).sum()
        aggregate_roa = (shares * roa).sum()

        op_results.append({
            "sic_code": int(sic),
            "fiscal_year": year,
            "unweighted_roa": round(mean_roa, 4),
            "aggregate_roa": round(aggregate_roa, 4),
            "op_covariance": round(covariance, 6),
            "reallocation_pct": round(covariance / abs(aggregate_roa) * 100 if aggregate_roa != 0 else 0, 1),
            "n_firms": len(grp),
        })

    op_df = pd.DataFrame(op_results)
    op_df.to_csv(DATA_DIR / "K02_olley_pakes.csv", index=False)
    print(f"Saved: K02_olley_pakes.csv ({len(op_df)} industry-years)")

    # Aggregate OP covariance over time
    op_annual = op_df.groupby("fiscal_year")["op_covariance"].mean()
    print(f"\nMean OP covariance by year (positive = productive firms get more share):")
    for year, cov in op_annual.items():
        print(f"  {int(year)}: {cov:.6f}")


if __name__ == "__main__":
    run()
