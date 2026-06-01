#!/usr/bin/env python3
"""
X03: Bartik shift-share instrument for concentration → markups.

Uses national industry growth trends as exogenous variation in local concentration.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base_clean.parquet"
IND_PANEL = Path(__file__).parent.parent / "S22" / "data" / "K01_industry_panel.csv"
MIN_YEAR = 2008


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    df = df[df["fiscal_year"] >= MIN_YEAR].copy()
    df = df.dropna(subset=["total_assets", "revenue", "sic_code"])
    df = df[(df["total_assets"] > 0) & (df["revenue"] > 0)]
    df["sic_code_int"] = df["sic_code"].astype(int)
    print(f"Loaded {len(df):,} rows")

    # Load industry panel for HHI
    if not IND_PANEL.exists():
        print("ERROR: K01_industry_panel.csv not found. Run K01 first.")
        return

    ind = pd.read_csv(IND_PANEL)
    ind["sic_code"] = ind["sic_code"].astype(int)
    hhi_data = ind[["sic_code", "fiscal_year", "hhi_revenue", "total_revenue", "n_firms"]].dropna()
    print(f"Industry HHI: {len(hhi_data):,} industry-years")

    # Merge HHI into firm panel
    df = df.merge(hhi_data, left_on=["sic_code_int", "fiscal_year"],
                   right_on=["sic_code", "fiscal_year"], how="left", suffixes=("", "_ind"))

    # --- Bartik Instrument Construction ---
    print("\n=== Bartik Instrument ===")

    # Shift: national industry revenue growth
    ind_sorted = hhi_data.sort_values(["sic_code", "fiscal_year"])
    ind_sorted["rev_growth"] = ind_sorted.groupby("sic_code")["total_revenue"].pct_change()

    # For single-industry firms: Bartik = national industry growth
    df = df.merge(
        ind_sorted[["sic_code", "fiscal_year", "rev_growth"]].rename(columns={"rev_growth": "bartik_instrument"}),
        left_on=["sic_code_int", "fiscal_year"],
        right_on=["sic_code", "fiscal_year"],
        how="left", suffixes=("", "_bartik")
    )

    n_bartik = df["bartik_instrument"].notna().sum()
    print(f"Bartik instrument: {n_bartik:,} observations")

    # Prepare variables
    df["operating_margin_w"] = df["operating_margin"].copy()
    df["inv_rate"] = df["capital_expenditures"].fillna(0).abs() / df["total_assets"]
    df["buyback_rate"] = df["buyback_amount"].fillna(0).abs() / df["total_assets"]
    df["log_assets"] = np.log(df["total_assets"].clip(lower=1))

    for col in ["operating_margin_w", "inv_rate", "buyback_rate", "roa"]:
        if col in df.columns:
            lo, hi = df[col].dropna().quantile(0.01), df[col].dropna().quantile(0.99)
            df[col] = df[col].clip(lo, hi)

    reg_data = df.dropna(subset=["hhi_revenue", "bartik_instrument", "operating_margin_w", "log_assets"])
    print(f"Regression sample: {len(reg_data):,} obs")

    if len(reg_data) < 500:
        print("Insufficient data for Bartik IV")
        return

    results = []

    # --- First Stage ---
    print("\n--- First Stage: HHI = f(Bartik, controls) ---")
    X_first = sm.add_constant(reg_data[["bartik_instrument", "log_assets"]])
    first = sm.OLS(reg_data["hhi_revenue"], X_first).fit(cov_type="HC1")
    f_stat = first.fvalue
    print(f"  β(Bartik) = {first.params['bartik_instrument']:.6f} (p={first.pvalues['bartik_instrument']:.4f})")
    print(f"  F-stat = {f_stat:.1f} ({'STRONG' if f_stat > 10 else 'WEAK'})")

    results.append({
        "stage": "first_stage",
        "dep_var": "hhi_revenue",
        "beta_bartik": round(first.params["bartik_instrument"], 6),
        "f_stat": round(f_stat, 2),
        "n_obs": int(first.nobs),
    })

    reg_data = reg_data.copy()
    reg_data["hhi_hat"] = first.fittedvalues

    # --- Second Stage for each outcome ---
    for outcome, label in [("operating_margin_w", "markup"), ("inv_rate", "investment"),
                            ("buyback_rate", "buybacks"), ("roa", "profit_rate")]:
        out_data = reg_data.dropna(subset=[outcome])
        if len(out_data) < 200:
            continue

        # OLS
        X_ols = sm.add_constant(out_data[["hhi_revenue", "log_assets"]])
        ols = sm.OLS(out_data[outcome], X_ols).fit(cov_type="HC1")

        # 2SLS
        X_iv = sm.add_constant(out_data[["hhi_hat", "log_assets"]])
        iv = sm.OLS(out_data[outcome], X_iv).fit(cov_type="HC1")

        print(f"\n  {label}:")
        print(f"    OLS:  β(HHI) = {ols.params['hhi_revenue']:.6f} (p={ols.pvalues['hhi_revenue']:.4f})")
        print(f"    2SLS: β(HHI) = {iv.params['hhi_hat']:.6f} (p={iv.pvalues['hhi_hat']:.4f})")

        results.append({
            "stage": "OLS",
            "dep_var": label,
            "beta_hhi": round(ols.params["hhi_revenue"], 6),
            "se": round(ols.bse["hhi_revenue"], 6),
            "pvalue": round(ols.pvalues["hhi_revenue"], 4),
            "n_obs": int(ols.nobs),
            "r2": round(ols.rsquared, 4),
        })
        results.append({
            "stage": "2SLS",
            "dep_var": label,
            "beta_hhi": round(iv.params["hhi_hat"], 6),
            "se": round(iv.bse["hhi_hat"], 6),
            "pvalue": round(iv.pvalues["hhi_hat"], 4),
            "n_obs": int(iv.nobs),
            "r2": round(iv.rsquared, 4),
        })

    # Save
    results_df = pd.DataFrame(results)
    results_df.to_csv(DATA_DIR / "X03_bartik_results.csv", index=False)
    print(f"\nSaved: X03_bartik_results.csv ({len(results_df)} estimates)")

    pd.DataFrame([{
        "first_stage_F": round(f_stat, 2),
        "first_stage_beta": round(first.params["bartik_instrument"], 6),
        "n_industries": reg_data["sic_code_int"].nunique(),
        "n_obs": int(first.nobs),
    }]).to_csv(DATA_DIR / "X03_first_stage.csv", index=False)


if __name__ == "__main__":
    run()
