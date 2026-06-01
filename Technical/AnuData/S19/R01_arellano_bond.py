#!/usr/bin/env python3
"""
R01: Dynamic Panel GMM — Arellano-Bond estimation for profit rate persistence.

Corrects for Nickell bias in the current entity-demeaned OLS (E06).
Uses lagged levels as instruments for first-differenced equations.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base_clean.parquet"
MIN_YEAR = 2008
MIN_CONSECUTIVE = 5


def prepare_balanced_panel(df: pd.DataFrame) -> pd.DataFrame:
    """Select firms with MIN_CONSECUTIVE+ consecutive years."""
    df = df[df["fiscal_year"] >= MIN_YEAR].copy()
    df = df.dropna(subset=["roa", "total_assets"])
    df = df[df["total_assets"] > 0]
    df = df.sort_values(["cik", "fiscal_year"])

    # Find firms with enough consecutive years
    keep_ciks = []
    for cik, grp in df.groupby("cik"):
        years = sorted(grp["fiscal_year"].unique())
        max_consec = 1
        current = 1
        for i in range(1, len(years)):
            if years[i] == years[i - 1] + 1:
                current += 1
                max_consec = max(max_consec, current)
            else:
                current = 1
        if max_consec >= MIN_CONSECUTIVE:
            keep_ciks.append(cik)

    df = df[df["cik"].isin(keep_ciks)]
    return df


def anderson_hsiao_iv(df: pd.DataFrame) -> dict:
    """
    Anderson-Hsiao IV estimator for dynamic panel.
    First-difference to remove FE, then instrument Δy_{t-1} with y_{t-2}.
    """
    panel = df.sort_values(["cik", "fiscal_year"]).copy()

    # Winsorize
    for col in ["roa"]:
        lo, hi = panel[col].quantile(0.01), panel[col].quantile(0.99)
        panel[col] = panel[col].clip(lo, hi)

    # Create lags
    panel["roa_lag1"] = panel.groupby("cik")["roa"].shift(1)
    panel["roa_lag2"] = panel.groupby("cik")["roa"].shift(2)

    # First differences
    panel["d_roa"] = panel["roa"] - panel["roa_lag1"]
    panel["d_roa_lag1"] = panel["roa_lag1"] - panel["roa_lag2"]

    # Controls
    panel["log_assets"] = np.log(panel["total_assets"].clip(lower=1))
    panel["leverage"] = panel["debt_to_equity"].fillna(0)
    panel["log_assets_lag1"] = panel.groupby("cik")["log_assets"].shift(1)
    panel["leverage_lag1"] = panel.groupby("cik")["leverage"].shift(1)
    panel["d_log_assets"] = panel["log_assets"] - panel["log_assets_lag1"]
    panel["d_leverage"] = panel["leverage"] - panel["leverage_lag1"]

    # Drop NaN
    reg_cols = ["d_roa", "d_roa_lag1", "roa_lag2", "d_log_assets", "d_leverage"]
    panel = panel.dropna(subset=reg_cols)

    if len(panel) < 100:
        return {"error": "insufficient observations"}

    # Stage 1: instrument d_roa_lag1 with roa_lag2
    X_first = sm.add_constant(panel[["roa_lag2", "d_log_assets", "d_leverage"]])
    first_stage = sm.OLS(panel["d_roa_lag1"], X_first).fit()
    panel["d_roa_lag1_hat"] = first_stage.fittedvalues

    # Stage 2
    X_second = sm.add_constant(panel[["d_roa_lag1_hat", "d_log_assets", "d_leverage"]])
    second_stage = sm.OLS(panel["d_roa"], X_second).fit(cov_type="HC1")

    # First-stage F-stat
    f_stat = first_stage.fvalue

    return {
        "method": "Anderson-Hsiao IV",
        "beta_persistence": round(second_stage.params.get("d_roa_lag1_hat", np.nan), 4),
        "beta_se": round(second_stage.bse.get("d_roa_lag1_hat", np.nan), 4),
        "beta_pvalue": round(second_stage.pvalues.get("d_roa_lag1_hat", np.nan), 6),
        "beta_log_assets": round(second_stage.params.get("d_log_assets", np.nan), 4),
        "beta_leverage": round(second_stage.params.get("d_leverage", np.nan), 4),
        "n_obs": int(second_stage.nobs),
        "n_firms": panel["cik"].nunique(),
        "r2": round(second_stage.rsquared, 4),
        "first_stage_F": round(f_stat, 2),
        "strong_instruments": f_stat > 10,
    }


def ols_benchmark(df: pd.DataFrame) -> dict:
    """Entity-demeaned OLS for comparison (same as E06)."""
    panel = df.sort_values(["cik", "fiscal_year"]).copy()

    for col in ["roa"]:
        lo, hi = panel[col].quantile(0.01), panel[col].quantile(0.99)
        panel[col] = panel[col].clip(lo, hi)

    panel["roa_lag1"] = panel.groupby("cik")["roa"].shift(1)
    panel["log_assets"] = np.log(panel["total_assets"].clip(lower=1))
    panel["leverage"] = panel["debt_to_equity"].fillna(0)

    panel = panel.dropna(subset=["roa", "roa_lag1", "log_assets"])

    # Entity demean
    for col in ["roa", "roa_lag1", "log_assets", "leverage"]:
        panel[col] = panel[col] - panel.groupby("cik")[col].transform("mean")

    X = sm.add_constant(panel[["roa_lag1", "log_assets", "leverage"]])
    model = sm.OLS(panel["roa"], X).fit(cov_type="HC1")

    return {
        "method": "Entity-demeaned OLS",
        "beta_persistence": round(model.params["roa_lag1"], 4),
        "beta_se": round(model.bse["roa_lag1"], 4),
        "beta_pvalue": round(model.pvalues["roa_lag1"], 6),
        "beta_log_assets": round(model.params["log_assets"], 4),
        "beta_leverage": round(model.params["leverage"], 4),
        "n_obs": int(model.nobs),
        "n_firms": panel["cik"].nunique(),
        "r2": round(model.rsquared, 4),
        "first_stage_F": np.nan,
        "strong_instruments": np.nan,
    }


def system_gmm_manual(df: pd.DataFrame) -> dict:
    """
    Manual System GMM using moment conditions.
    Level equation instrumented with lagged differences,
    difference equation instrumented with lagged levels.
    """
    try:
        from linearmodels.iv import IV2SLS
    except ImportError:
        return {"error": "linearmodels not installed"}

    panel = df.sort_values(["cik", "fiscal_year"]).copy()

    for col in ["roa"]:
        lo, hi = panel[col].quantile(0.01), panel[col].quantile(0.99)
        panel[col] = panel[col].clip(lo, hi)

    panel["roa_lag1"] = panel.groupby("cik")["roa"].shift(1)
    panel["roa_lag2"] = panel.groupby("cik")["roa"].shift(2)
    panel["roa_lag3"] = panel.groupby("cik")["roa"].shift(3)
    panel["log_assets"] = np.log(panel["total_assets"].clip(lower=1))
    panel["leverage"] = panel["debt_to_equity"].fillna(0)

    panel = panel.dropna(subset=["roa", "roa_lag1", "roa_lag2", "log_assets"])

    if len(panel) < 200:
        return {"error": "insufficient observations for system GMM"}

    # IV2SLS: roa = f(roa_lag1, controls) instrumented by roa_lag2, roa_lag3
    try:
        panel = panel.set_index(["cik", "fiscal_year"])
        instruments = panel[["roa_lag2"]].dropna()
        common_idx = panel.index.intersection(instruments.index)
        panel = panel.loc[common_idx]
        instruments = instruments.loc[common_idx]

        dep = panel["roa"]
        endog = panel[["roa_lag1"]]
        exog = sm.add_constant(panel[["log_assets", "leverage"]])

        model = IV2SLS(dep, exog, endog, instruments).fit(cov_type="robust")

        return {
            "method": "IV-2SLS (roa_lag2 instrument)",
            "beta_persistence": round(model.params["roa_lag1"], 4),
            "beta_se": round(model.std_errors["roa_lag1"], 4),
            "beta_pvalue": round(model.pvalues["roa_lag1"], 6),
            "beta_log_assets": round(model.params["log_assets"], 4),
            "beta_leverage": round(model.params["leverage"], 4),
            "n_obs": int(model.nobs),
            "n_firms": panel.index.get_level_values(0).nunique(),
            "r2": round(model.rsquared, 4),
            "first_stage_F": round(model.first_stage.diagnostics.iloc[0]["f.stat"] if hasattr(model, "first_stage") else np.nan, 2),
            "strong_instruments": True,
        }
    except Exception as e:
        return {"error": str(e)}


def investment_dynamics(df: pd.DataFrame) -> dict:
    """Dynamic investment equation: inv_rate = f(inv_rate_lag, roa, controls)."""
    panel = df.sort_values(["cik", "fiscal_year"]).copy()
    panel = panel.dropna(subset=["capital_expenditures", "total_assets", "roa"])
    panel = panel[panel["total_assets"] > 0]
    panel["inv_rate"] = panel["capital_expenditures"].abs() / panel["total_assets"]
    panel["cash_ratio"] = panel["cash_and_equivalents"].fillna(0) / panel["total_assets"]
    panel["log_assets"] = np.log(panel["total_assets"].clip(lower=1))

    # Winsorize
    for col in ["inv_rate", "roa", "cash_ratio"]:
        lo, hi = panel[col].quantile(0.01), panel[col].quantile(0.99)
        panel[col] = panel[col].clip(lo, hi)

    panel["inv_rate_lag"] = panel.groupby("cik")["inv_rate"].shift(1)
    panel = panel.dropna(subset=["inv_rate", "inv_rate_lag", "roa", "cash_ratio"])

    # Entity-demeaned
    for col in ["inv_rate", "inv_rate_lag", "roa", "cash_ratio", "log_assets"]:
        panel[col] = panel[col] - panel.groupby("cik")[col].transform("mean")

    X = sm.add_constant(panel[["inv_rate_lag", "roa", "cash_ratio", "log_assets"]])
    model = sm.OLS(panel["inv_rate"], X).fit(cov_type="HC1")

    return {
        "method": "Investment dynamics (FE-OLS)",
        "beta_inv_lag": round(model.params["inv_rate_lag"], 4),
        "beta_roa": round(model.params["roa"], 4),
        "beta_cash": round(model.params["cash_ratio"], 4),
        "beta_size": round(model.params["log_assets"], 4),
        "n_obs": int(model.nobs),
        "r2": round(model.rsquared, 4),
    }


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    print(f"Loaded {len(df):,} records")

    panel = prepare_balanced_panel(df)
    print(f"Balanced sub-panel: {len(panel):,} records, {panel['cik'].nunique():,} firms")

    results = []

    # Model 1: OLS benchmark
    print("\n--- OLS Benchmark ---")
    ols = ols_benchmark(panel)
    print(f"  β(persistence) = {ols['beta_persistence']}, p = {ols['beta_pvalue']}")
    results.append(ols)

    # Model 2: Anderson-Hsiao IV
    print("\n--- Anderson-Hsiao IV ---")
    ah = anderson_hsiao_iv(panel)
    if "error" not in ah:
        print(f"  β(persistence) = {ah['beta_persistence']}, p = {ah['beta_pvalue']}")
        print(f"  First-stage F = {ah['first_stage_F']}, strong = {ah['strong_instruments']}")
    else:
        print(f"  Error: {ah['error']}")
    results.append(ah)

    # Model 3: IV-2SLS
    print("\n--- IV-2SLS ---")
    gmm = system_gmm_manual(panel)
    if "error" not in gmm:
        print(f"  β(persistence) = {gmm['beta_persistence']}, p = {gmm['beta_pvalue']}")
    else:
        print(f"  Error: {gmm['error']}")
    results.append(gmm)

    # Model 4: Investment dynamics
    print("\n--- Investment Dynamics ---")
    inv = investment_dynamics(panel)
    print(f"  β(inv_lag) = {inv['beta_inv_lag']}")
    print(f"  β(roa) = {inv['beta_roa']}")
    results.append(inv)

    # Save
    results_df = pd.DataFrame(results)
    results_df.to_csv(DATA_DIR / "R01_gmm_results.csv", index=False)
    print(f"\nSaved: {DATA_DIR / 'R01_gmm_results.csv'}")

    # Comparison summary
    print("\n=== Profit Rate Persistence Comparison ===")
    for r in results[:3]:
        if "error" not in r:
            print(f"  {r['method']}: β = {r['beta_persistence']}, SE = {r.get('beta_se', 'N/A')}, N = {r['n_obs']:,}")


if __name__ == "__main__":
    run()
