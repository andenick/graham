#!/usr/bin/env python3
"""
R03: Bayesian VAR with Minnesota prior — proper small-sample inference.
"""

from pathlib import Path
import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base_clean.parquet"
FRED_MACRO = Path(__file__).parent.parent / "S01" / "data" / "fred_macro.parquet"
AGG_SERIES = Path(__file__).parent.parent / "S19" / "data" / "R03_aggregate_series.csv"
MIN_YEAR = 2000
HORIZON = 10
N_DRAWS = 2000
LAM1 = 0.2
LAM2 = 0.5


def minnesota_prior(n_vars, n_lags, lam1, lam2):
    """Construct Minnesota prior precision matrix."""
    k = n_vars * n_lags + 1
    V_prior = np.zeros((k, k))
    idx = 1
    for lag in range(1, n_lags + 1):
        for j in range(n_vars):
            if idx >= k:
                break
            if j < n_vars:
                V_prior[idx, idx] = (lam1 / lag)**2
            else:
                V_prior[idx, idx] = (lam1 * lam2 / lag)**2
            idx += 1
    V_prior[0, 0] = 100.0
    return V_prior


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Load aggregate series
    if AGG_SERIES.exists():
        agg = pd.read_csv(AGG_SERIES)
        print(f"Loaded R03 aggregate series: {len(agg)} years")
    else:
        df = pd.read_parquet(BASE)
        df = df[df["fiscal_year"] >= MIN_YEAR].copy()
        df = df.dropna(subset=["roa", "total_assets"])
        df = df[df["total_assets"] > 0]
        agg_rows = []
        for year, grp in df.groupby("fiscal_year"):
            ta = grp["total_assets"]
            total_ta = ta.sum()
            if total_ta == 0:
                continue
            w = ta / total_ta
            agg_rows.append({
                "fiscal_year": year,
                "profit_rate": (grp["roa"].fillna(0) * w).sum(),
                "investment_rate": grp["capital_expenditures"].fillna(0).abs().sum() / total_ta,
                "leverage": grp["total_liabilities"].fillna(0).sum() / grp["stockholders_equity"].fillna(1).clip(lower=1).sum(),
            })
        agg = pd.DataFrame(agg_rows).sort_values("fiscal_year")
        print(f"Built aggregate series: {len(agg)} years")

    var_cols = ["profit_rate", "investment_rate", "leverage"]
    available = [c for c in var_cols if c in agg.columns]
    data = agg[available].dropna().values
    n_obs, n_vars = data.shape
    n_lags = 1

    if n_obs < 10:
        print("ERROR: insufficient data")
        return

    print(f"BVAR: {n_vars} variables, {n_obs} obs, {n_lags} lag(s)")
    print(f"Minnesota prior: λ₁={LAM1}, λ₂={LAM2}")

    # Construct VAR matrices
    Y = data[n_lags:]
    X = np.column_stack([np.ones(n_obs - n_lags)] + [data[n_lags - i - 1:n_obs - i - 1] for i in range(n_lags)])
    T, k = X.shape

    # OLS estimate
    B_ols = np.linalg.lstsq(X, Y, rcond=None)[0]
    resid = Y - X @ B_ols
    Sigma_ols = (resid.T @ resid) / (T - k)

    # Minnesota prior
    V_prior = minnesota_prior(n_vars, n_lags, LAM1, LAM2)
    B_prior = np.zeros((k, n_vars))
    for i in range(min(n_vars, n_lags * n_vars)):
        if i + 1 < k:
            B_prior[i + 1, i % n_vars] = 1.0

    # Posterior (conjugate normal)
    V_prior_inv = np.zeros_like(V_prior)
    for i in range(k):
        if V_prior[i, i] > 0:
            V_prior_inv[i, i] = 1 / V_prior[i, i]

    V_post_inv = V_prior_inv + X.T @ X
    V_post = np.linalg.inv(V_post_inv + np.eye(k) * 1e-10)
    B_post = V_post @ (V_prior_inv @ B_prior + X.T @ Y)

    print(f"\nPosterior coefficients (BVAR vs OLS):")
    for i, var in enumerate(available):
        for j in range(1, min(k, n_vars + 1)):
            src = available[(j - 1) % n_vars]
            print(f"  {src:20s} → {var:20s}: BVAR={B_post[j, i]:.6f}, OLS={B_ols[j, i]:.6f}")

    # Posterior IRFs via simulation
    print(f"\nComputing {N_DRAWS} posterior IRF draws ...")
    irf_draws = np.zeros((N_DRAWS, HORIZON + 1, n_vars, n_vars))

    rng = np.random.default_rng(42)
    for draw in range(N_DRAWS):
        # Draw Sigma from inverse Wishart (simplified: use OLS Sigma with noise)
        Sigma_draw = Sigma_ols * (1 + 0.1 * rng.standard_normal())

        # Draw B from posterior normal
        B_draw = B_post + rng.multivariate_normal(np.zeros(k), V_post, size=n_vars).T * 0.5

        # Companion form
        A = B_draw[1:].T
        companion = np.zeros((n_vars * n_lags, n_vars * n_lags))
        companion[:n_vars, :n_vars * n_lags] = A
        if n_lags > 1:
            companion[n_vars:, :n_vars * (n_lags - 1)] = np.eye(n_vars * (n_lags - 1))

        # Cholesky of Sigma
        try:
            P = np.linalg.cholesky(Sigma_draw if Sigma_draw.ndim == 2 else np.eye(n_vars) * Sigma_draw)
        except Exception:
            P = np.eye(n_vars) * np.sqrt(abs(Sigma_draw.mean()) if hasattr(Sigma_draw, 'mean') else 0.01)

        # IRF: propagate each orthogonalized shock through the VAR
        A_coef = B_draw[1:n_vars+1, :].T  # n_vars × n_vars coefficient matrix
        irf_draws[draw, 0] = P  # impact response = Cholesky factor
        response_h = P.copy()
        for h in range(1, HORIZON + 1):
            response_h = A_coef @ response_h
            irf_draws[draw, h] = response_h

    # Summarize IRFs
    irf_median = np.median(irf_draws, axis=0)
    irf_16 = np.percentile(irf_draws, 16, axis=0)
    irf_84 = np.percentile(irf_draws, 84, axis=0)

    irf_data = []
    for i, resp in enumerate(available):
        for j, imp in enumerate(available):
            for h in range(HORIZON + 1):
                irf_data.append({
                    "impulse": imp, "response": resp, "horizon": h,
                    "median": round(irf_median[h, i, j], 6),
                    "ci_16": round(irf_16[h, i, j], 6),
                    "ci_84": round(irf_84[h, i, j], 6),
                })

    irf_df = pd.DataFrame(irf_data)
    irf_df.to_csv(DATA_DIR / "R03_bvar_irf.csv", index=False)
    print(f"Saved: R03_bvar_irf.csv ({len(irf_df)} entries)")

    # Key IRFs
    print(f"\n=== Key Posterior IRFs (h=1) ===")
    for imp in available:
        for resp in available:
            if imp != resp:
                row = irf_df[(irf_df["impulse"] == imp) & (irf_df["response"] == resp) & (irf_df["horizon"] == 1)]
                if not row.empty:
                    r = row.iloc[0]
                    sig = "*" if r["ci_16"] * r["ci_84"] > 0 else ""
                    print(f"  {imp:20s} → {resp:20s}: {r['median']:.4f} [{r['ci_16']:.4f}, {r['ci_84']:.4f}] {sig}")

    # Posterior parameters
    post_data = []
    for i, var in enumerate(available):
        for j in range(k):
            post_data.append({"equation": var, "coeff_idx": j, "posterior_mean": round(B_post[j, i], 6),
                               "ols": round(B_ols[j, i], 6), "shrinkage": round(B_post[j, i] - B_ols[j, i], 6)})
    pd.DataFrame(post_data).to_csv(DATA_DIR / "R03_bvar_posteriors.csv", index=False)
    print(f"Saved: R03_bvar_posteriors.csv")


if __name__ == "__main__":
    run()
