#!/usr/bin/env python3
"""
R02: Buyback-Investment IV — TCJA as natural experiment.

Instruments buyback intensity with TCJA exposure (pre-2018 ETR × post-2017)
to identify causal crowding-out of investment.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base_clean.parquet"
MIN_YEAR = 2008


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    df = df[df["fiscal_year"] >= MIN_YEAR].copy()
    df = df.dropna(subset=["capital_expenditures", "total_assets", "buyback_amount"])
    df = df[df["total_assets"] > 0]
    print(f"Loaded {len(df):,} records")

    # Compute rates
    df["inv_rate"] = df["capital_expenditures"].abs() / df["total_assets"]
    df["buyback_rate"] = df["buyback_amount"].abs() / df["total_assets"]
    df["cash_ratio"] = df["cash_and_equivalents"].fillna(0) / df["total_assets"]
    df["log_assets"] = np.log(df["total_assets"].clip(lower=1))
    df["leverage"] = df["debt_to_equity"].fillna(0)

    # Winsorize
    for col in ["inv_rate", "buyback_rate", "roa", "cash_ratio", "leverage"]:
        if col in df.columns:
            lo, hi = df[col].quantile(0.01), df[col].quantile(0.99)
            df[col] = df[col].clip(lo, hi)

    # --- Instrument: TCJA exposure ---
    # Pre-TCJA effective tax rate (2015-2017 average)
    pre_tcja = df[df["fiscal_year"].between(2015, 2017)].groupby("cik").agg(
        pre_etr=("effective_tax_rate", "mean") if "effective_tax_rate" in df.columns else ("roa", "mean"),
    ).reset_index()

    # If no ETR, use income_tax_expense / income_before_tax
    if "effective_tax_rate" not in df.columns or pre_tcja["pre_etr"].isna().all():
        tax_data = df[df["fiscal_year"].between(2015, 2017)].copy()
        tax_data = tax_data.dropna(subset=["income_tax_expense", "income_before_tax"])
        tax_data = tax_data[tax_data["income_before_tax"] > 0]
        tax_data["etr"] = tax_data["income_tax_expense"] / tax_data["income_before_tax"]
        tax_data["etr"] = tax_data["etr"].clip(0, 0.6)
        pre_tcja = tax_data.groupby("cik")["etr"].mean().reset_index()
        pre_tcja.columns = ["cik", "pre_etr"]

    df = df.merge(pre_tcja, on="cik", how="left")
    df["post_tcja"] = (df["fiscal_year"] >= 2018).astype(int)
    df["tcja_exposure"] = df["pre_etr"].fillna(0) * df["post_tcja"]

    # Drop rows missing instrument
    reg_data = df.dropna(subset=["inv_rate", "buyback_rate", "tcja_exposure", "log_assets", "roa"])
    print(f"Regression sample: {len(reg_data):,} obs, {reg_data['cik'].nunique():,} firms")

    results = []

    # --- OLS baseline ---
    print("\n--- OLS: inv_rate = f(buyback_rate, controls) ---")
    X_ols = sm.add_constant(reg_data[["buyback_rate", "log_assets", "roa", "cash_ratio", "leverage"]])
    ols = sm.OLS(reg_data["inv_rate"], X_ols).fit(cov_type="HC1")
    print(f"  β(buyback) = {ols.params['buyback_rate']:.4f} (p={ols.pvalues['buyback_rate']:.4f})")
    results.append({
        "method": "OLS",
        "beta_buyback": round(ols.params["buyback_rate"], 4),
        "beta_se": round(ols.bse["buyback_rate"], 4),
        "beta_pvalue": round(ols.pvalues["buyback_rate"], 6),
        "n_obs": int(ols.nobs),
        "r2": round(ols.rsquared, 4),
        "first_stage_F": np.nan,
    })

    # --- First stage ---
    print("\n--- First Stage: buyback_rate = f(tcja_exposure, controls) ---")
    X_first = sm.add_constant(reg_data[["tcja_exposure", "log_assets", "roa", "cash_ratio", "leverage"]])
    first = sm.OLS(reg_data["buyback_rate"], X_first).fit(cov_type="HC1")
    f_stat = first.fvalue
    print(f"  β(tcja_exposure) = {first.params['tcja_exposure']:.4f} (p={first.pvalues['tcja_exposure']:.4f})")
    print(f"  F-stat = {f_stat:.1f} ({'STRONG' if f_stat > 10 else 'WEAK'})")

    # --- IV/2SLS ---
    print("\n--- 2SLS: inv_rate = f(buyback_rate_hat, controls) ---")
    reg_data["buyback_rate_hat"] = first.fittedvalues

    X_iv = sm.add_constant(reg_data[["buyback_rate_hat", "log_assets", "roa", "cash_ratio", "leverage"]])
    iv = sm.OLS(reg_data["inv_rate"], X_iv).fit(cov_type="HC1")
    print(f"  β(buyback_hat) = {iv.params['buyback_rate_hat']:.4f} (p={iv.pvalues['buyback_rate_hat']:.4f})")

    results.append({
        "method": "2SLS (TCJA instrument)",
        "beta_buyback": round(iv.params["buyback_rate_hat"], 4),
        "beta_se": round(iv.bse["buyback_rate_hat"], 4),
        "beta_pvalue": round(iv.pvalues["buyback_rate_hat"], 6),
        "n_obs": int(iv.nobs),
        "r2": round(iv.rsquared, 4),
        "first_stage_F": round(f_stat, 2),
    })

    # --- Reduced form ---
    print("\n--- Reduced Form: inv_rate = f(tcja_exposure, controls) ---")
    X_rf = sm.add_constant(reg_data[["tcja_exposure", "log_assets", "roa", "cash_ratio", "leverage"]])
    rf = sm.OLS(reg_data["inv_rate"], X_rf).fit(cov_type="HC1")
    print(f"  β(tcja_exposure) = {rf.params['tcja_exposure']:.4f} (p={rf.pvalues['tcja_exposure']:.4f})")

    results.append({
        "method": "Reduced Form",
        "beta_buyback": round(rf.params["tcja_exposure"], 4),
        "beta_se": round(rf.bse["tcja_exposure"], 4),
        "beta_pvalue": round(rf.pvalues["tcja_exposure"], 6),
        "n_obs": int(rf.nobs),
        "r2": round(rf.rsquared, 4),
        "first_stage_F": np.nan,
    })

    # --- Hausman test (OLS vs IV) ---
    hausman_diff = abs(ols.params["buyback_rate"] - iv.params["buyback_rate_hat"])
    print(f"\n  Hausman difference: {hausman_diff:.4f}")
    print(f"  {'Endogeneity likely' if hausman_diff > 2 * ols.bse['buyback_rate'] else 'OLS may be consistent'}")

    # Save
    results_df = pd.DataFrame(results)
    results_df.to_csv(DATA_DIR / "R02_iv_results.csv", index=False)
    print(f"\nSaved: {DATA_DIR / 'R02_iv_results.csv'}")


if __name__ == "__main__":
    run()
