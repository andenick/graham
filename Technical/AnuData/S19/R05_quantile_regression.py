#!/usr/bin/env python3
"""
R05: Quantile Regression — profit rate convergence across the distribution.

Tests whether convergence β differs at the 10th vs 90th percentile.
Shaikh: symmetric equalization. Neoclassical: asymmetric (exit barriers).
"""

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.regression.quantile_regression import QuantReg

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base_clean.parquet"
MIN_YEAR = 2008
QUANTILES = [0.10, 0.25, 0.50, 0.75, 0.90]


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    df = df[df["fiscal_year"] >= MIN_YEAR].copy()
    df = df.dropna(subset=["roa", "total_assets"])
    df = df[df["total_assets"] > 0]
    print(f"Loaded {len(df):,} records")

    # Prepare
    df = df.sort_values(["cik", "fiscal_year"])
    df["roa_lag"] = df.groupby("cik")["roa"].shift(1)
    df["log_assets"] = np.log(df["total_assets"].clip(lower=1))
    df = df.dropna(subset=["roa", "roa_lag", "log_assets"])

    # Tighter winsorize for quantile regression stability
    for col in ["roa", "roa_lag"]:
        lo, hi = df[col].quantile(0.02), df[col].quantile(0.98)
        df[col] = df[col].clip(lo, hi)

    # Add sector dummies instead of entity demeaning (QR has no FE transformation)
    top_sectors = df["sector"].value_counts().head(8).index
    for s in top_sectors:
        df[f"sec_{s[:6]}"] = (df["sector"] == s).astype(float)
    sector_cols = [c for c in df.columns if c.startswith("sec_")]

    print(f"Regression sample: {len(df):,} obs, {df['cik'].nunique():,} firms")

    # --- Overall quantile regression ---
    print("\n=== Overall Quantile Regression ===")
    X = sm.add_constant(df[["roa_lag", "log_assets"] + sector_cols])
    y = df["roa"]

    results = []
    for q in QUANTILES:
        model = QuantReg(y, X).fit(q=q, bandwidth="hsheather")
        results.append({
            "quantile": q,
            "sector": "ALL",
            "beta_persistence": round(model.params["roa_lag"], 4),
            "beta_se": round(model.bse["roa_lag"], 4),
            "beta_pvalue": round(model.pvalues["roa_lag"], 6),
            "beta_size": round(model.params["log_assets"], 6),
            "n_obs": int(len(y)),
            "pseudo_r2": round(model.prsquared, 4),
        })
        print(f"  τ={q:.2f}: β={model.params['roa_lag']:.4f} (SE={model.bse['roa_lag']:.4f})")

    # Interquantile range test
    beta_10 = results[0]["beta_persistence"]
    beta_90 = results[4]["beta_persistence"]
    se_10 = results[0]["beta_se"]
    se_90 = results[4]["beta_se"]
    iqr_diff = beta_90 - beta_10
    iqr_se = np.sqrt(se_10**2 + se_90**2)
    iqr_z = iqr_diff / iqr_se if iqr_se > 0 else 0
    iqr_p = 2 * (1 - __import__("scipy").stats.norm.cdf(abs(iqr_z)))

    print(f"\n  Interquantile (τ=0.90 - τ=0.10):")
    print(f"    Δβ = {iqr_diff:.4f}, z = {iqr_z:.2f}, p = {iqr_p:.4f}")
    if iqr_p < 0.05:
        if iqr_diff > 0:
            print("    → ASYMMETRIC: higher persistence at top (neoclassical)")
        else:
            print("    → ASYMMETRIC: higher persistence at bottom (exit barriers)")
    else:
        print("    → SYMMETRIC: cannot reject equal convergence (Shaikh)")

    # --- By sector ---
    print("\n=== Sector-Level Quantile Regression ===")
    sector_results = []
    for sector in sorted(df["sector"].dropna().unique()):
        sub = df[df["sector"] == sector]
        if len(sub) < 500:
            continue

        X_s = sm.add_constant(sub[["roa_lag", "log_assets"]])
        y_s = sub["roa"]

        for q in [0.10, 0.50, 0.90]:
            try:
                model = QuantReg(y_s, X_s).fit(q=q)
                sector_results.append({
                    "quantile": q,
                    "sector": sector,
                    "beta_persistence": round(model.params["roa_lag"], 4),
                    "beta_se": round(model.bse["roa_lag"], 4),
                    "beta_pvalue": round(model.pvalues["roa_lag"], 6),
                    "beta_size": round(model.params["log_assets"], 6),
                    "n_obs": int(len(y_s)),
                    "pseudo_r2": round(model.prsquared, 4),
                })
            except Exception:
                pass

        # Check symmetry for this sector
        b10 = [r for r in sector_results if r["sector"] == sector and r["quantile"] == 0.10]
        b90 = [r for r in sector_results if r["sector"] == sector and r["quantile"] == 0.90]
        if b10 and b90:
            diff = b90[0]["beta_persistence"] - b10[0]["beta_persistence"]
            sym = "symmetric" if abs(diff) < 0.05 else ("top-sticky" if diff > 0 else "bottom-sticky")
            print(f"  {sector[:25]:25s}: β10={b10[0]['beta_persistence']:.3f}, β90={b90[0]['beta_persistence']:.3f}, Δ={diff:+.3f} ({sym})")

    all_results = results + sector_results
    results_df = pd.DataFrame(all_results)
    results_df.to_csv(DATA_DIR / "R05_quantile_convergence.csv", index=False)
    print(f"\nSaved: {DATA_DIR / 'R05_quantile_convergence.csv'}")

    # Coefficients summary
    coeff_summary = pd.DataFrame(results)[["quantile", "beta_persistence", "beta_se", "beta_pvalue", "pseudo_r2"]]
    coeff_summary["iqr_diff"] = iqr_diff
    coeff_summary["iqr_p"] = iqr_p
    coeff_summary.to_csv(DATA_DIR / "R05_quantile_coefficients.csv", index=False)
    print(f"Saved: {DATA_DIR / 'R05_quantile_coefficients.csv'}")


if __name__ == "__main__":
    run()
