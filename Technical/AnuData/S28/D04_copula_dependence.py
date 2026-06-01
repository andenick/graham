#!/usr/bin/env python3
"""
D04: Copula tail dependence between sectors.

Clayton (lower tail) and Gumbel (upper tail) copulas to measure
whether sectors crash together more than they boom together.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.stats import rankdata

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base_clean.parquet"
MIN_YEAR = 2008


def empirical_cdf(x):
    return rankdata(x) / (len(x) + 1)


def clayton_loglik(theta, u, v):
    if theta <= 0:
        return 1e10
    n = len(u)
    ll = n * np.log(1 + theta)
    ll += -(1 + theta) * (np.log(u) + np.log(v)).sum()
    arg = u**(-theta) + v**(-theta) - 1
    arg = np.clip(arg, 1e-10, None)
    ll += -(2 + 1/theta) * np.log(arg).sum()
    return -ll


def gumbel_loglik(theta, u, v):
    if theta < 1:
        return 1e10
    u = np.clip(u, 0.02, 0.98)
    v = np.clip(v, 0.02, 0.98)
    lu = -np.log(u)
    lv = -np.log(v)
    A = (lu**theta + lv**theta)**(1.0/theta)
    # Log-density directly to avoid underflow
    log_C = -A
    log_pdf = (log_C
               + (theta - 1) * (np.log(lu) + np.log(lv))
               + np.log(A**(2.0 - 2.0/theta) + (theta - 1) * A**(1.0 - 2.0/theta))
               - np.log(u * v))
    log_pdf = np.clip(log_pdf, -50, 50)
    return -np.sum(log_pdf)


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    df = df[df["fiscal_year"] >= MIN_YEAR].copy()
    df = df.dropna(subset=["roa", "total_assets", "sector"])
    df = df[df["total_assets"] > 0]
    print(f"Loaded {len(df):,} rows")

    # Sector-level annual ROA
    sector_roa = {}
    for sector in df["sector"].unique():
        sub = df[df["sector"] == sector]
        annual = sub.groupby("fiscal_year").apply(
            lambda g: np.average(g["roa"].fillna(0), weights=g["total_assets"].fillna(1)),
            include_groups=False
        )
        if len(annual) >= 10:
            sector_roa[sector] = annual

    sectors = sorted(sector_roa.keys())
    print(f"Sectors with ≥10 years: {len(sectors)}")

    # Pairwise copula estimation
    results = []
    for i, s1 in enumerate(sectors):
        for j, s2 in enumerate(sectors):
            if j <= i:
                continue

            r1 = sector_roa[s1]
            r2 = sector_roa[s2]
            common = r1.index.intersection(r2.index)
            if len(common) < 8:
                continue

            x = r1[common].values
            y = r2[common].values

            # Transform to uniform margins
            u = empirical_cdf(x)
            v = empirical_cdf(y)
            u = np.clip(u, 0.01, 0.99)
            v = np.clip(v, 0.01, 0.99)

            # Pearson correlation
            pearson_r = np.corrcoef(x, y)[0, 1]

            # Clayton copula (lower tail)
            try:
                res_c = minimize_scalar(lambda t: clayton_loglik(t, u, v), bounds=(0.01, 20), method="bounded")
                theta_c = res_c.x
                lambda_L = 2**(-1/theta_c) if theta_c > 0 else 0
            except Exception:
                theta_c, lambda_L = np.nan, np.nan

            # Gumbel copula (upper tail)
            try:
                res_g = minimize_scalar(lambda t: gumbel_loglik(t, u, v), bounds=(1.001, 8), method="bounded")
                theta_g = res_g.x
                lambda_U = 2 - 2**(1/theta_g) if theta_g > 1 else 0
            except Exception:
                theta_g, lambda_U = np.nan, np.nan

            results.append({
                "sector_1": s1,
                "sector_2": s2,
                "pearson_r": round(pearson_r, 4),
                "clayton_theta": round(theta_c, 4) if pd.notna(theta_c) else np.nan,
                "lower_tail_dep": round(lambda_L, 4) if pd.notna(lambda_L) else np.nan,
                "gumbel_theta": round(theta_g, 4) if pd.notna(theta_g) else np.nan,
                "upper_tail_dep": round(lambda_U, 4) if pd.notna(lambda_U) else np.nan,
                "n_years": len(common),
            })

    results_df = pd.DataFrame(results)
    results_df.to_csv(DATA_DIR / "D04_copula_params.csv", index=False)
    print(f"\nSaved: D04_copula_params.csv ({len(results_df)} pairs)")

    # Tail dependence matrix
    print("\n=== Highest Lower Tail Dependence (crash-together) ===")
    top_crash = results_df.nlargest(10, "lower_tail_dep")
    for _, row in top_crash.iterrows():
        print(f"  {row['sector_1'][:20]:20s} × {row['sector_2'][:20]:20s}: λ_L={row['lower_tail_dep']:.3f}, ρ={row['pearson_r']:.3f}")

    print("\n=== Highest Upper Tail Dependence (boom-together) ===")
    top_boom = results_df.nlargest(10, "upper_tail_dep")
    for _, row in top_boom.iterrows():
        print(f"  {row['sector_1'][:20]:20s} × {row['sector_2'][:20]:20s}: λ_U={row['upper_tail_dep']:.3f}, ρ={row['pearson_r']:.3f}")

    # Asymmetry: do sectors crash together more than boom?
    valid = results_df.dropna(subset=["lower_tail_dep", "upper_tail_dep"])
    if not valid.empty:
        mean_lower = valid["lower_tail_dep"].mean()
        mean_upper = valid["upper_tail_dep"].mean()
        print(f"\n  Mean lower tail dep: {mean_lower:.4f}")
        print(f"  Mean upper tail dep: {mean_upper:.4f}")
        if mean_lower > mean_upper:
            print("  → ASYMMETRIC: sectors crash together MORE than they boom together (systemic risk)")
        else:
            print("  → Symmetric or upper-heavy dependence")

    # Save tail dependence matrix
    sectors_in_results = sorted(set(results_df["sector_1"]) | set(results_df["sector_2"]))
    tail_matrix = pd.DataFrame(0.0, index=sectors_in_results, columns=sectors_in_results)
    for _, row in results_df.iterrows():
        if pd.notna(row["lower_tail_dep"]):
            tail_matrix.loc[row["sector_1"], row["sector_2"]] = row["lower_tail_dep"]
            tail_matrix.loc[row["sector_2"], row["sector_1"]] = row["lower_tail_dep"]
    np.fill_diagonal(tail_matrix.values, 1.0)
    tail_matrix.to_csv(DATA_DIR / "D04_tail_dependence.csv")
    print(f"Saved: D04_tail_dependence.csv")


if __name__ == "__main__":
    run()
