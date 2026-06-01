#!/usr/bin/env python3
"""
R01: Mundlak-Chamberlain Correlated Random Effects.

Recovers between-firm variation while controlling for unobserved heterogeneity.
Tests whether between-firm and within-firm effects differ.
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
    df = df.dropna(subset=["roa", "total_assets"])
    df = df[df["total_assets"] > 0]
    print(f"Loaded {len(df):,} rows, {df['cik'].nunique():,} firms")

    df["log_assets"] = np.log(df["total_assets"].clip(lower=1))
    df["leverage"] = df["debt_to_equity"].fillna(0)
    df["inv_rate"] = df["capital_expenditures"].fillna(0).abs() / df["total_assets"]
    df["cash_ratio"] = df["cash_and_equivalents"].fillna(0) / df["total_assets"]
    df["buyback_rate"] = df["buyback_amount"].fillna(0).abs() / df["total_assets"]

    time_varying = ["log_assets", "leverage", "inv_rate", "cash_ratio", "buyback_rate"]

    for col in time_varying + ["roa"]:
        lo, hi = df[col].quantile(0.01), df[col].quantile(0.99)
        df[col] = df[col].clip(lo, hi)

    # Compute firm-level means (Mundlak terms)
    firm_means = df.groupby("cik")[time_varying].mean()
    firm_means.columns = [f"{c}_bar" for c in time_varying]
    df = df.merge(firm_means, on="cik", how="left")

    mundlak_terms = [f"{c}_bar" for c in time_varying]
    reg_data = df.dropna(subset=["roa"] + time_varying + mundlak_terms)
    print(f"Regression sample: {len(reg_data):,} obs")

    results = []

    # --- Model 1: Pooled OLS ---
    X_ols = sm.add_constant(reg_data[time_varying])
    m_ols = sm.OLS(reg_data["roa"], X_ols).fit(cov_type="HC1")
    results.append({"model": "Pooled_OLS", **{f"beta_{c}": round(m_ols.params[c], 6) for c in time_varying},
                     "r2": round(m_ols.rsquared, 4), "n_obs": int(m_ols.nobs)})

    # --- Model 2: Fixed Effects (within estimator) ---
    df_fe = reg_data.copy()
    for col in time_varying + ["roa"]:
        df_fe[col] = df_fe[col] - df_fe.groupby("cik")[col].transform("mean")
    X_fe = sm.add_constant(df_fe[time_varying])
    m_fe = sm.OLS(df_fe["roa"], X_fe).fit(cov_type="HC1")
    results.append({"model": "Fixed_Effects", **{f"beta_{c}": round(m_fe.params[c], 6) for c in time_varying},
                     "r2": round(m_fe.rsquared, 4), "n_obs": int(m_fe.nobs)})

    # --- Model 3: CRE (Mundlak) ---
    X_cre = sm.add_constant(reg_data[time_varying + mundlak_terms])
    m_cre = sm.OLS(reg_data["roa"], X_cre).fit(cov_type="HC1")

    within_betas = {c: round(m_cre.params[c], 6) for c in time_varying}
    between_betas = {c: round(m_cre.params[f"{c}_bar"], 6) for c in time_varying}

    results.append({"model": "CRE_Mundlak",
                     **{f"beta_{c}": within_betas[c] for c in time_varying},
                     **{f"beta_{c}_bar": between_betas[c] for c in time_varying},
                     "r2": round(m_cre.rsquared, 4), "n_obs": int(m_cre.nobs)})

    # Hausman test: are Mundlak terms jointly significant?
    from scipy.stats import chi2
    r_matrix = np.zeros((len(mundlak_terms), len(m_cre.params)))
    for i, mt in enumerate(mundlak_terms):
        j = list(m_cre.params.index).index(mt)
        r_matrix[i, j] = 1
    wald_result = m_cre.wald_test(r_matrix, use_f=False)
    wald_stat = float(np.asarray(wald_result.statistic).flat[0])
    wald_p = float(chi2.sf(wald_stat, len(mundlak_terms)))

    print(f"\n=== Correlated Random Effects ===")
    print(f"\nWithin-firm effects (β₁):")
    for c in time_varying:
        print(f"  {c:20s}: {within_betas[c]:+.6f} (p={m_cre.pvalues[c]:.4f})")

    print(f"\nBetween-firm effects (β₂):")
    for c in time_varying:
        print(f"  {c:20s}: {between_betas[c]:+.6f} (p={m_cre.pvalues[f'{c}_bar']:.4f})")

    print(f"\nHausman test (H₀: Mundlak terms = 0):")
    print(f"  χ² = {wald_stat:.2f}, p = {wald_p:.4f}")
    print(f"  {'REJECT: between-firm variation matters' if wald_p < 0.05 else 'Cannot reject: FE sufficient'}")

    # Key comparison: within vs between for size
    print(f"\n=== Within vs Between: Size ===")
    print(f"  Within β(log_assets):  {within_betas['log_assets']:+.6f}")
    print(f"  Between β(log_assets): {between_betas['log_assets']:+.6f}")
    if within_betas["log_assets"] > 0 and between_betas["log_assets"] > 0:
        print("  → Larger firms ARE more profitable AND growing firms become more profitable")
    elif within_betas["log_assets"] <= 0 and between_betas["log_assets"] > 0:
        print("  → Larger firms ARE more profitable BUT growth doesn't help (selection, not causation)")

    # Save
    results_df = pd.DataFrame(results)
    results_df.to_csv(DATA_DIR / "R01_cre_results.csv", index=False)
    print(f"\nSaved: R01_cre_results.csv ({len(results_df)} models)")


if __name__ == "__main__":
    run()
