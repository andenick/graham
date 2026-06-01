#!/usr/bin/env python3
"""
P01: Levinsohn-Petrin TFP estimation.

Two-stage control function approach using intermediate inputs (COGS)
as proxy for unobserved productivity. Estimated by SIC 2-digit industry.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base_clean.parquet"
MIN_YEAR = 2008
MIN_INDUSTRY_OBS = 200
POLY_DEGREE = 3


def estimate_lp_industry(data: pd.DataFrame, sic: int) -> tuple[pd.DataFrame, dict]:
    """Estimate LP production function for one industry."""
    d = data.copy()
    d["log_y"] = np.log(d["revenue"].clip(lower=1))
    d["log_l"] = np.log(d["sga_expense"].clip(lower=1))
    d["log_k"] = np.log(d["capital_stock_pi"].clip(lower=1))
    d["log_m"] = np.log(d["cost_of_revenue"].clip(lower=1))

    for col in ["log_y", "log_l", "log_k", "log_m"]:
        lo, hi = d[col].quantile(0.01), d[col].quantile(0.99)
        d[col] = d[col].clip(lo, hi)

    # Stage 1: estimate φ(l, k, m) to get predicted Y net of labor
    # Y = β_L * L + φ(K, M) + ε
    # where φ(K, M) = β_K * K + ω(M, K)
    # Approximate φ with polynomial in (K, M)
    poly_terms = [d["log_k"], d["log_m"]]
    if POLY_DEGREE >= 2:
        poly_terms.extend([d["log_k"]**2, d["log_m"]**2, d["log_k"]*d["log_m"]])
    if POLY_DEGREE >= 3:
        poly_terms.extend([d["log_k"]**3, d["log_m"]**3])

    poly_names = ["k", "m"]
    if POLY_DEGREE >= 2:
        poly_names.extend(["k2", "m2", "km"])
    if POLY_DEGREE >= 3:
        poly_names.extend(["k3", "m3"])

    X_s1 = pd.DataFrame(dict(zip(poly_names, poly_terms)))
    X_s1["log_l"] = d["log_l"]
    X_s1 = sm.add_constant(X_s1)

    model_s1 = sm.OLS(d["log_y"], X_s1).fit()
    beta_l = model_s1.params["log_l"]

    # φ_hat = predicted Y - β_L * L
    d["phi_hat"] = model_s1.fittedvalues - beta_l * d["log_l"]

    # Stage 2: identify β_K using timing assumption
    # φ_t = β_K * K_t + h(φ_{t-1} - β_K * K_{t-1})
    # Use GMM/NLS: for a grid of β_K values, estimate h() and check moment condition
    d = d.sort_values(["cik", "fiscal_year"])
    d["phi_lag"] = d.groupby("cik")["phi_hat"].shift(1)
    d["log_k_lag"] = d.groupby("cik")["log_k"].shift(1)
    d2 = d.dropna(subset=["phi_lag", "log_k_lag"])

    if len(d2) < 50:
        return pd.DataFrame(), {"error": "insufficient stage 2 obs"}

    # GMM moment condition: E[ξ * K] = 0 where ξ = ω - E[ω|ω_lag]
    # For each β_K: compute ω, regress on ω_lag, get residual ξ, minimize |E[ξ*K]|
    best_beta_k = 0.3
    best_moment = np.inf

    for beta_k_try in np.arange(0.01, 0.90, 0.02):
        omega_hat = d2["phi_hat"].values - beta_k_try * d2["log_k"].values
        omega_lag = d2["phi_lag"].values - beta_k_try * d2["log_k_lag"].values

        X_s2 = sm.add_constant(omega_lag)
        try:
            m = sm.OLS(omega_hat, X_s2).fit()
            xi = m.resid
            moment = abs(np.mean(xi * d2["log_k"].values))
            if moment < best_moment:
                best_moment = moment
                best_beta_k = beta_k_try
        except Exception:
            pass

    # Final TFP with best β_K
    d["tfp_lp"] = d["log_y"] - beta_l * d["log_l"] - best_beta_k * d["log_k"]

    params = {
        "sic_2digit": sic,
        "beta_l": round(beta_l, 4),
        "beta_k": round(best_beta_k, 4),
        "returns_to_scale": round(beta_l + best_beta_k, 4),
        "n_obs_s1": int(model_s1.nobs),
        "n_obs_s2": len(d2),
        "r2_s1": round(model_s1.rsquared, 4),
    }

    return d[["cik", "fiscal_year", "tfp_lp"]], params


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    df = df[df["fiscal_year"] >= MIN_YEAR].copy()

    required = ["revenue", "sga_expense", "capital_stock_pi", "cost_of_revenue", "sic_2digit"]
    df = df.dropna(subset=required)
    df = df[(df["revenue"] > 0) & (df["sga_expense"] > 0) &
            (df["capital_stock_pi"] > 0) & (df["cost_of_revenue"] > 0)]
    print(f"Loaded {len(df):,} rows with all required columns")

    all_tfp = []
    all_params = []

    industries = df["sic_2digit"].value_counts()
    eligible = industries[industries >= MIN_INDUSTRY_OBS]
    print(f"\nEstimating TFP for {len(eligible)} industries (≥{MIN_INDUSTRY_OBS} obs each)")

    for sic in sorted(eligible.index):
        ind_data = df[df["sic_2digit"] == sic]
        tfp_df, params = estimate_lp_industry(ind_data, int(sic))

        if not tfp_df.empty:
            all_tfp.append(tfp_df)
            all_params.append(params)
            rts = params["returns_to_scale"]
            print(f"  SIC {int(sic):2d}: β_L={params['beta_l']:.3f}, β_K={params['beta_k']:.3f}, RTS={rts:.3f}, N={params['n_obs_s1']:,}")

    if not all_tfp:
        print("ERROR: No TFP estimates produced")
        return

    # Combine
    tfp_combined = pd.concat(all_tfp, ignore_index=True)
    params_df = pd.DataFrame(all_params)

    # Winsorize TFP
    lo, hi = tfp_combined["tfp_lp"].quantile(0.01), tfp_combined["tfp_lp"].quantile(0.99)
    tfp_combined["tfp_lp"] = tfp_combined["tfp_lp"].clip(lo, hi)

    # Save TFP
    tfp_combined.to_csv(DATA_DIR / "P01_firm_tfp.csv", index=False)
    print(f"\nSaved: P01_firm_tfp.csv ({len(tfp_combined):,} firm-years)")

    # Save parameters
    params_df.to_csv(DATA_DIR / "P01_production_params.csv", index=False)
    print(f"Saved: P01_production_params.csv ({len(params_df)} industries)")

    # Merge TFP into panel
    panel = pd.read_parquet(BASE)
    if "tfp_lp" in panel.columns:
        panel.drop(columns=["tfp_lp"], inplace=True)
    panel = panel.merge(tfp_combined[["cik", "fiscal_year", "tfp_lp"]], on=["cik", "fiscal_year"], how="left")
    panel.to_parquet(BASE, index=False)
    n_tfp = panel["tfp_lp"].notna().sum()
    print(f"\nPanel updated: {n_tfp:,} rows with TFP ({n_tfp/len(panel)*100:.1f}%)")
    print(f"  Median TFP: {panel['tfp_lp'].median():.4f}")
    print(f"  TFP std: {panel['tfp_lp'].std():.4f}")

    # Summary
    print(f"\n=== Production Function Summary ===")
    print(f"  Median β_L: {params_df['beta_l'].median():.3f}")
    print(f"  Median β_K: {params_df['beta_k'].median():.3f}")
    print(f"  Median RTS: {params_df['returns_to_scale'].median():.3f}")
    irts = (params_df["returns_to_scale"] > 1.05).sum()
    drts = (params_df["returns_to_scale"] < 0.95).sum()
    crts = len(params_df) - irts - drts
    print(f"  IRTS: {irts}, CRTS: {crts}, DRTS: {drts}")


if __name__ == "__main__":
    run()
