#!/usr/bin/env python3
"""
Q03: Stochastic Frontier Analysis — efficiency decomposition.

MLE estimation of normal-half-normal composed error model.
Separates inefficiency from noise in production function residuals.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base_clean.parquet"
MIN_YEAR = 2008
MIN_INDUSTRY_OBS = 100


def sfa_log_likelihood(params, y, X):
    """Log-likelihood for normal-half-normal SFA model."""
    n_beta = X.shape[1]
    beta = params[:n_beta]
    log_sigma2 = params[n_beta]
    log_lambda = params[n_beta + 1]

    sigma2 = np.exp(log_sigma2)
    lam = np.exp(log_lambda)
    sigma = np.sqrt(sigma2)

    eps = y - X @ beta
    z = -eps * lam / sigma

    ll = -0.5 * np.log(2 * np.pi) - 0.5 * np.log(sigma2) - 0.5 * eps**2 / sigma2 + np.log(2 * norm.cdf(z))
    return -np.sum(ll)


def estimate_sfa(data: pd.DataFrame, sic: int) -> tuple[pd.DataFrame, dict]:
    """Estimate SFA for one industry."""
    d = data.copy()
    d["log_y"] = np.log(d["revenue"].clip(lower=1))
    d["log_l"] = np.log(d["sga_expense"].clip(lower=1))
    d["log_k"] = np.log(d["capital_stock_pi"].clip(lower=1))

    for col in ["log_y", "log_l", "log_k"]:
        lo, hi = d[col].quantile(0.02), d[col].quantile(0.98)
        d[col] = d[col].clip(lo, hi)

    y = d["log_y"].values
    X = np.column_stack([np.ones(len(d)), d["log_l"].values, d["log_k"].values])

    # OLS starting values
    from numpy.linalg import lstsq
    beta_ols, _, _, _ = lstsq(X, y, rcond=None)
    resid_ols = y - X @ beta_ols
    sigma2_start = np.var(resid_ols)

    x0 = np.concatenate([beta_ols, [np.log(sigma2_start), np.log(1.0)]])

    try:
        result = minimize(sfa_log_likelihood, x0, args=(y, X), method="Nelder-Mead",
                          options={"maxiter": 5000, "xatol": 1e-8})

        if not result.success:
            return pd.DataFrame(), {"error": "optimization failed", "sic_2digit": sic}

        beta = result.x[:3]
        sigma2 = np.exp(result.x[3])
        lam = np.exp(result.x[4])
        sigma = np.sqrt(sigma2)
        sigma_u2 = sigma2 * lam**2 / (1 + lam**2)
        sigma_v2 = sigma2 / (1 + lam**2)

        eps = y - X @ beta

        # Jondrow et al. (1982) point estimates of inefficiency
        mu_star = -eps * sigma_u2 / sigma2
        sigma_star = np.sqrt(sigma_u2 * sigma_v2 / sigma2)
        u_hat = mu_star + sigma_star * (norm.pdf(mu_star / sigma_star) / norm.cdf(mu_star / sigma_star))
        u_hat = np.clip(u_hat, 0, None)

        # Technical efficiency
        te = np.exp(-u_hat)

        d["inefficiency"] = u_hat
        d["tech_efficiency"] = te

        params = {
            "sic_2digit": sic,
            "beta_const": round(beta[0], 4),
            "beta_l": round(beta[1], 4),
            "beta_k": round(beta[2], 4),
            "sigma2": round(sigma2, 6),
            "lambda": round(lam, 4),
            "sigma_u2": round(sigma_u2, 6),
            "sigma_v2": round(sigma_v2, 6),
            "mean_te": round(te.mean(), 4),
            "median_te": round(np.median(te), 4),
            "n_obs": len(d),
            "converged": result.success,
        }

        return d[["cik", "fiscal_year", "tech_efficiency", "inefficiency"]], params

    except Exception as e:
        return pd.DataFrame(), {"error": str(e), "sic_2digit": sic}


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    df = df[df["fiscal_year"] >= MIN_YEAR].copy()

    required = ["revenue", "sga_expense", "capital_stock_pi", "sic_2digit"]
    df = df.dropna(subset=required)
    df = df[(df["revenue"] > 0) & (df["sga_expense"] > 0) & (df["capital_stock_pi"] > 0)]
    print(f"Loaded {len(df):,} rows with required columns")

    industries = df["sic_2digit"].value_counts()
    eligible = industries[industries >= MIN_INDUSTRY_OBS]
    print(f"Estimating SFA for {len(eligible)} industries (≥{MIN_INDUSTRY_OBS} obs)")

    all_te = []
    all_params = []

    for sic in sorted(eligible.index):
        ind_data = df[df["sic_2digit"] == sic]
        te_df, params = estimate_sfa(ind_data, int(sic))

        if not te_df.empty:
            all_te.append(te_df)
            all_params.append(params)
            print(f"  SIC {int(sic):2d}: TE={params['mean_te']:.3f}, λ={params['lambda']:.3f}, N={params['n_obs']:,}")
        elif "error" in params:
            pass  # silently skip

    if not all_te:
        print("ERROR: No SFA estimates produced")
        return

    te_combined = pd.concat(all_te, ignore_index=True)
    params_df = pd.DataFrame(all_params)

    te_combined.to_csv(DATA_DIR / "Q03_sfa_efficiency.csv", index=False)
    print(f"\nSaved: Q03_sfa_efficiency.csv ({len(te_combined):,} firm-years)")

    params_df.to_csv(DATA_DIR / "Q03_frontier_params.csv", index=False)
    print(f"Saved: Q03_frontier_params.csv ({len(params_df)} industries)")

    # Cross with zombie status
    print("\n=== Efficiency × Zombie ===")
    panel = pd.read_parquet(BASE)
    panel = panel[panel["fiscal_year"] >= MIN_YEAR]
    ie = panel["interest_expense"].fillna(0)
    oi = panel["operating_income"].fillna(0)
    panel["is_zombie"] = (ie > 0) & (oi < ie)

    merged = te_combined.merge(
        panel[["cik", "fiscal_year", "is_zombie"]], on=["cik", "fiscal_year"], how="left"
    )
    zombie_te = merged.groupby("is_zombie")["tech_efficiency"].mean()
    for status, te in zombie_te.items():
        label = "Zombie" if status else "Viable"
        print(f"  {label}: mean TE = {te:.4f}")

    print(f"\n  Overall mean TE: {te_combined['tech_efficiency'].mean():.4f}")
    print(f"  Overall median TE: {te_combined['tech_efficiency'].median():.4f}")


if __name__ == "__main__":
    run()
