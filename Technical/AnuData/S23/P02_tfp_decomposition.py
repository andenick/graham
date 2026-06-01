#!/usr/bin/env python3
"""
P02: TFP vs Market Power Decomposition.

Olley-Pakes reallocation, De Loecker-Warzynski markups,
regression decomposition of profit rates into TFP vs market power.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base_clean.parquet"
TFP_PATH = DATA_DIR / "P01_firm_tfp.csv"
PARAMS_PATH = DATA_DIR / "P01_production_params.csv"
IND_PANEL = Path(__file__).parent.parent / "S22" / "data" / "K01_industry_panel.csv"
MIN_YEAR = 2008


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    df = df[df["fiscal_year"] >= MIN_YEAR].copy()
    df = df.dropna(subset=["roa", "total_assets", "revenue"])
    df = df[df["total_assets"] > 0]
    print(f"Loaded {len(df):,} rows")

    # Check TFP availability
    has_tfp = "tfp_lp" in df.columns and df["tfp_lp"].notna().sum() > 1000
    if has_tfp:
        n_tfp = df["tfp_lp"].notna().sum()
        print(f"TFP available: {n_tfp:,} observations")
    else:
        print("No TFP in panel. Loading from P01 output ...")
        if TFP_PATH.exists():
            tfp = pd.read_csv(TFP_PATH, dtype={"cik": str})
            tfp["cik"] = tfp["cik"].str.zfill(10)
            df = df.merge(tfp[["cik", "fiscal_year", "tfp_lp"]], on=["cik", "fiscal_year"], how="left", suffixes=("", "_new"))
            if "tfp_lp_new" in df.columns:
                df["tfp_lp"] = df["tfp_lp_new"].fillna(df.get("tfp_lp", np.nan))
                df.drop(columns=["tfp_lp_new"], inplace=True)
            has_tfp = df["tfp_lp"].notna().sum() > 1000
            print(f"TFP loaded: {df['tfp_lp'].notna().sum():,} observations")

    # --- De Loecker-Warzynski Markups ---
    print("\n=== Markup Estimation ===")

    # Load production function parameters
    if PARAMS_PATH.exists():
        params = pd.read_csv(PARAMS_PATH)
        beta_l_map = params.set_index("sic_2digit")["beta_l"].to_dict()
    else:
        beta_l_map = {}

    # Markup = θ_L × (Revenue / Labor Cost)
    df["sic_2digit_int"] = df["sic_2digit"].fillna(0).astype(int)
    df["theta_l"] = df["sic_2digit_int"].map(beta_l_map).fillna(0.6)

    rev = df["revenue"]
    labor = df["sga_expense"].fillna(0)
    df["markup"] = np.where(
        labor > 0,
        df["theta_l"] * (rev / labor),
        np.nan
    )

    # Winsorize
    if df["markup"].notna().sum() > 100:
        lo, hi = df["markup"].quantile(0.01), df["markup"].quantile(0.99)
        df["markup"] = df["markup"].clip(lo, hi)

    n_markup = df["markup"].notna().sum()
    print(f"Markups computed: {n_markup:,} observations")
    if n_markup > 0:
        print(f"  Median markup: {df['markup'].median():.3f}")
        print(f"  Mean markup: {df['markup'].mean():.3f}")
        print(f"  Markup > 1 (market power): {(df['markup'] > 1).sum():,} ({(df['markup'] > 1).mean()*100:.1f}%)")

    # Sector markups
    print("\nMarkups by sector:")
    sector_mu = df.groupby("sector")["markup"].median().sort_values(ascending=False)
    for sector, mu in sector_mu.head(10).items():
        print(f"  {sector[:30]:30s}: {mu:.3f}")

    # --- Regression Decomposition ---
    print("\n=== Profit Rate Decomposition ===")

    # Load industry HHI
    if IND_PANEL.exists():
        ind = pd.read_csv(IND_PANEL)
        hhi_merge = ind[["sic_code", "fiscal_year", "hhi_revenue"]].dropna()
        hhi_merge["sic_code"] = hhi_merge["sic_code"].astype(int)
        df["sic_code_int"] = df["sic_code"].fillna(0).astype(int)
        df = df.merge(hhi_merge, left_on=["sic_code_int", "fiscal_year"],
                       right_on=["sic_code", "fiscal_year"], how="left", suffixes=("", "_ind"))

    df["log_assets"] = np.log(df["total_assets"].clip(lower=1))

    # Winsorize ROA
    for col in ["roa"]:
        lo, hi = df[col].quantile(0.01), df[col].quantile(0.99)
        df[col] = df[col].clip(lo, hi)

    # Full decomposition regression
    reg_cols = ["log_assets"]
    if has_tfp:
        reg_cols.append("tfp_lp")
    if n_markup > 0:
        reg_cols.append("markup")
    if "hhi_revenue" in df.columns:
        reg_cols.append("hhi_revenue")

    reg_data = df.dropna(subset=["roa"] + reg_cols)
    if len(reg_data) > 500:
        X = sm.add_constant(reg_data[reg_cols])
        model = sm.OLS(reg_data["roa"], X).fit(cov_type="HC1")

        print(f"\n  ROA = f({', '.join(reg_cols)})")
        print(f"  R² = {model.rsquared:.4f}, N = {int(model.nobs):,}")
        for col in reg_cols:
            print(f"    β({col}) = {model.params[col]:.6f} (p={model.pvalues[col]:.4f})")

        # Partial R² (contribution of each variable)
        partial_r2 = {}
        for drop_col in reg_cols:
            remaining = [c for c in reg_cols if c != drop_col]
            X_reduced = sm.add_constant(reg_data[remaining])
            m_reduced = sm.OLS(reg_data["roa"], X_reduced).fit()
            partial_r2[drop_col] = round(model.rsquared - m_reduced.rsquared, 4)

        print(f"\n  Partial R² (unique contribution):")
        total_partial = sum(partial_r2.values())
        for col, pr2 in sorted(partial_r2.items(), key=lambda x: -x[1]):
            pct = pr2 / total_partial * 100 if total_partial > 0 else 0
            print(f"    {col}: {pr2:.4f} ({pct:.1f}% of explained)")

    # --- By Decade ---
    print("\n=== Decomposition by Period ===")
    periods = [(2008, 2013, "Pre-GFC recovery"), (2014, 2019, "Expansion"), (2020, 2024, "Post-COVID")]
    period_results = []

    for start, end, label in periods:
        pdata = reg_data[(reg_data["fiscal_year"] >= start) & (reg_data["fiscal_year"] <= end)]
        if len(pdata) < 200:
            continue
        X = sm.add_constant(pdata[reg_cols])
        m = sm.OLS(pdata["roa"], X).fit()
        row = {"period": label, "r2": round(m.rsquared, 4), "n_obs": int(m.nobs)}
        for col in reg_cols:
            row[f"beta_{col}"] = round(m.params[col], 6)
        period_results.append(row)
        print(f"  {label}: R²={m.rsquared:.4f}")

    # Save
    results = df[["cik", "fiscal_year", "markup", "sector"]].copy()
    if has_tfp:
        results["tfp_lp"] = df["tfp_lp"]
    results.to_csv(DATA_DIR / "P02_markups_tfp.csv", index=False)
    print(f"\nSaved: P02_markups_tfp.csv ({len(results):,} rows)")

    if period_results:
        pd.DataFrame(period_results).to_csv(DATA_DIR / "P02_decomposition.csv", index=False)
        print(f"Saved: P02_decomposition.csv")


if __name__ == "__main__":
    run()
