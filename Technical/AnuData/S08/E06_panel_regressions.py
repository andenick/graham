#!/usr/bin/env python3
"""
E06: Panel Regressions — formal econometric tests.

1. Profit rate convergence (Shaikh test): r_it = α + β*r_it-1 + FE. β < 1 = convergence.
2. Buyback-investment tradeoff: investment = f(buyback_intensity, controls)
3. Zombie determinants: P(zombie) = f(leverage, size, rates)
"""

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base.parquet"
MIN_YEAR = 2008


def profit_rate_convergence(df: pd.DataFrame) -> dict:
    """Test Shaikh's turbulent equalization: do profit rates mean-revert?"""
    panel = df[df["fiscal_year"] >= MIN_YEAR].dropna(subset=["roa", "total_assets"])
    panel = panel[panel["total_assets"] > 0]
    panel = panel.sort_values(["cik", "fiscal_year"])
    panel["roa_lag"] = panel.groupby("cik")["roa"].shift(1)
    panel = panel.dropna(subset=["roa_lag"])

    # Winsorize
    for col in ["roa", "roa_lag"]:
        lo, hi = panel[col].quantile(0.01), panel[col].quantile(0.99)
        panel[col] = panel[col].clip(lo, hi)

    # Entity-demeaned OLS (within estimator for fixed effects)
    panel = panel.copy()
    for col in ["roa", "roa_lag"]:
        panel[col] = panel[col] - panel.groupby("cik")[col].transform("mean")

    y = panel["roa"]
    X = sm.add_constant(panel[["roa_lag"]])
    model = sm.OLS(y, X).fit(cov_type="HC1")

    return {
        "test": "profit_rate_convergence",
        "beta_lag": round(model.params["roa_lag"], 4),
        "p_value": round(model.pvalues["roa_lag"], 6),
        "n_obs": int(model.nobs),
        "r2": round(model.rsquared, 4),
        "interpretation": "convergence" if model.params["roa_lag"] < 1 else "divergence",
    }


def buyback_investment_tradeoff(df: pd.DataFrame) -> dict:
    """Does buyback intensity predict lower investment?"""
    panel = df[df["fiscal_year"] >= MIN_YEAR].copy()
    panel = panel.dropna(subset=["capital_expenditures", "total_assets", "buyback_amount"])
    panel = panel[panel["total_assets"] > 0]

    panel["inv_rate"] = panel["capital_expenditures"] / panel["total_assets"]
    panel["buyback_rate"] = panel["buyback_amount"] / panel["total_assets"]
    panel["log_assets"] = np.log(panel["total_assets"].clip(lower=1))

    for col in ["inv_rate", "buyback_rate"]:
        lo, hi = panel[col].quantile(0.01), panel[col].quantile(0.99)
        panel[col] = panel[col].clip(lo, hi)

    y = panel["inv_rate"]
    X = sm.add_constant(panel[["buyback_rate", "log_assets"]])
    model = sm.OLS(y, X).fit(cov_type="HC1")

    return {
        "test": "buyback_investment_tradeoff",
        "beta_buyback": round(model.params["buyback_rate"], 6),
        "p_value": round(model.pvalues["buyback_rate"], 6),
        "beta_size": round(model.params["log_assets"], 6),
        "n_obs": int(model.nobs),
        "r2": round(model.rsquared, 4),
        "interpretation": "negative" if model.params["buyback_rate"] < 0 else "positive",
    }


def zombie_determinants(df: pd.DataFrame) -> dict:
    """What predicts zombie status?"""
    panel = df[df["fiscal_year"] >= MIN_YEAR].copy()
    panel = panel.dropna(subset=["operating_income", "interest_expense", "total_assets",
                                  "debt_to_equity", "fed_funds_rate"])
    panel = panel[panel["interest_expense"] > 0]

    panel["is_zombie"] = (panel["operating_income"] < panel["interest_expense"]).astype(int)
    panel["log_assets"] = np.log(panel["total_assets"].clip(lower=1))

    for col in ["debt_to_equity"]:
        lo, hi = panel[col].quantile(0.01), panel[col].quantile(0.99)
        panel[col] = panel[col].clip(lo, hi)

    y = panel["is_zombie"]
    X = sm.add_constant(panel[["debt_to_equity", "log_assets", "fed_funds_rate"]])

    model = sm.Logit(y, X).fit(disp=0)

    return {
        "test": "zombie_determinants",
        "beta_leverage": round(model.params["debt_to_equity"], 4),
        "beta_size": round(model.params["log_assets"], 4),
        "beta_fed_funds": round(model.params["fed_funds_rate"], 4),
        "p_leverage": round(model.pvalues["debt_to_equity"], 6),
        "p_size": round(model.pvalues["log_assets"], 6),
        "p_fed_funds": round(model.pvalues["fed_funds_rate"], 6),
        "n_obs": int(model.nobs),
        "pseudo_r2": round(model.prsquared, 4),
    }


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    print(f"Loaded {len(df):,} records")

    results = []

    print("\n1. Profit rate convergence ...")
    r1 = profit_rate_convergence(df)
    results.append(r1)
    print(f"  β(lag) = {r1['beta_lag']}, p = {r1['p_value']}, {r1['interpretation']}")

    print("\n2. Buyback-investment tradeoff ...")
    r2 = buyback_investment_tradeoff(df)
    results.append(r2)
    print(f"  β(buyback) = {r2['beta_buyback']}, p = {r2['p_value']}, {r2['interpretation']}")

    print("\n3. Zombie determinants ...")
    r3 = zombie_determinants(df)
    results.append(r3)
    print(f"  β(leverage) = {r3['beta_leverage']}, β(size) = {r3['beta_size']}, β(rates) = {r3['beta_fed_funds']}")

    path = DATA_DIR / "E06_regression_tables.csv"
    pd.DataFrame(results).to_csv(path, index=False)
    print(f"\nSaved: {path}")


if __name__ == "__main__":
    run()
