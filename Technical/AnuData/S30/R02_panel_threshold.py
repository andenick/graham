#!/usr/bin/env python3
"""
R02: Hansen (1999) panel threshold model.

Endogenously identifies leverage breakpoint where investment-profit link breaks.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base_clean.parquet"
MIN_YEAR = 2008
N_BOOTSTRAP = 300
GRID_SIZE = 100


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    df = df[df["fiscal_year"] >= MIN_YEAR].copy()
    df = df.dropna(subset=["roa", "total_assets", "capital_expenditures", "debt_to_equity"])
    df = df[df["total_assets"] > 0]

    df["inv_rate"] = df["capital_expenditures"].abs() / df["total_assets"]
    df["log_assets"] = np.log(df["total_assets"].clip(lower=1))

    for col in ["roa", "inv_rate", "debt_to_equity"]:
        lo, hi = df[col].quantile(0.02), df[col].quantile(0.98)
        df[col] = df[col].clip(lo, hi)

    threshold_var = "debt_to_equity"
    print(f"Loaded {len(df):,} rows")
    print(f"Threshold variable: {threshold_var}")
    print(f"  Range: [{df[threshold_var].min():.2f}, {df[threshold_var].max():.2f}]")

    # Grid search for threshold
    quantiles = np.linspace(0.15, 0.85, GRID_SIZE)
    grid = df[threshold_var].quantile(quantiles).values
    y = df["inv_rate"].values
    roa = df["roa"].values
    log_a = df["log_assets"].values
    q_var = df[threshold_var].values

    print(f"\n=== Grid Search ({GRID_SIZE} candidates) ===")
    best_ssr = np.inf
    best_gamma = None
    ssr_values = []

    for gamma in grid:
        low = q_var < gamma
        high = ~low
        if low.sum() < 100 or high.sum() < 100:
            continue

        X_low = sm.add_constant(np.column_stack([roa[low], log_a[low]]))
        X_high = sm.add_constant(np.column_stack([roa[high], log_a[high]]))

        try:
            m_low = sm.OLS(y[low], X_low).fit()
            m_high = sm.OLS(y[high], X_high).fit()
            ssr = m_low.ssr + m_high.ssr
            ssr_values.append({"gamma": gamma, "ssr": ssr})

            if ssr < best_ssr:
                best_ssr = ssr
                best_gamma = gamma
        except Exception:
            pass

    if best_gamma is None:
        print("ERROR: No valid threshold found")
        return

    print(f"  Threshold estimate: D/E = {best_gamma:.4f}")

    # Estimate regime-specific coefficients
    low = q_var < best_gamma
    high = ~low

    X_low = sm.add_constant(np.column_stack([roa[low], log_a[low]]))
    X_high = sm.add_constant(np.column_stack([roa[high], log_a[high]]))
    m_low = sm.OLS(y[low], X_low).fit(cov_type="HC1")
    m_high = sm.OLS(y[high], X_high).fit(cov_type="HC1")

    # Linear model (no threshold) for comparison
    X_all = sm.add_constant(np.column_stack([roa, log_a]))
    m_linear = sm.OLS(y, X_all).fit()
    linear_ssr = m_linear.ssr

    # LR statistic
    lr_stat = len(y) * np.log(linear_ssr / best_ssr)

    print(f"\n=== Regime-Specific Results ===")
    print(f"  Low leverage (D/E < {best_gamma:.2f}): N={low.sum():,}")
    print(f"    β(ROA → investment) = {m_low.params[1]:.6f} (p={m_low.pvalues[1]:.4f})")
    print(f"  High leverage (D/E ≥ {best_gamma:.2f}): N={high.sum():,}")
    print(f"    β(ROA → investment) = {m_high.params[1]:.6f} (p={m_high.pvalues[1]:.4f})")
    print(f"  Linear (no threshold): β(ROA) = {m_linear.params[1]:.6f}")
    print(f"  LR statistic: {lr_stat:.2f}")

    # Bootstrap test
    print(f"\n=== Bootstrap Test (H₀: no threshold, {N_BOOTSTRAP} reps) ===")
    lr_bootstrap = []
    rng = np.random.default_rng(42)

    for b in range(N_BOOTSTRAP):
        resid = m_linear.resid
        boot_y = m_linear.fittedvalues + resid[rng.choice(len(resid), len(resid), replace=True)]

        best_ssr_b = np.inf
        for gamma_b in grid[::5]:
            low_b = q_var < gamma_b
            high_b = ~low_b
            if low_b.sum() < 100 or high_b.sum() < 100:
                continue
            try:
                X_lb = sm.add_constant(np.column_stack([roa[low_b], log_a[low_b]]))
                X_hb = sm.add_constant(np.column_stack([roa[high_b], log_a[high_b]]))
                m_lb = sm.OLS(boot_y[low_b], X_lb).fit()
                m_hb = sm.OLS(boot_y[high_b], X_hb).fit()
                ssr_b = m_lb.ssr + m_hb.ssr
                if ssr_b < best_ssr_b:
                    best_ssr_b = ssr_b
            except Exception:
                pass

        m_lin_b = sm.OLS(boot_y, X_all).fit()
        if best_ssr_b < np.inf:
            lr_b = len(y) * np.log(m_lin_b.ssr / best_ssr_b)
            lr_bootstrap.append(lr_b)

    if lr_bootstrap:
        bootstrap_p = np.mean(np.array(lr_bootstrap) > lr_stat)
        print(f"  Bootstrap p-value: {bootstrap_p:.4f}")
        print(f"  {'THRESHOLD SIGNIFICANT' if bootstrap_p < 0.05 else 'Threshold NOT significant'}")
    else:
        bootstrap_p = np.nan
        print("  Bootstrap failed")

    # Save
    results = {
        "threshold_gamma": best_gamma,
        "lr_statistic": round(lr_stat, 2),
        "bootstrap_p": round(bootstrap_p, 4) if pd.notna(bootstrap_p) else np.nan,
        "n_low": int(low.sum()),
        "n_high": int(high.sum()),
        "beta_roa_low": round(m_low.params[1], 6),
        "beta_roa_high": round(m_high.params[1], 6),
        "p_roa_low": round(m_low.pvalues[1], 4),
        "p_roa_high": round(m_high.pvalues[1], 4),
        "beta_roa_linear": round(m_linear.params[1], 6),
    }
    pd.DataFrame([results]).to_csv(DATA_DIR / "R02_threshold_results.csv", index=False)
    print(f"\nSaved: R02_threshold_results.csv")

    pd.DataFrame(ssr_values).to_csv(DATA_DIR / "R02_regime_split.csv", index=False)


if __name__ == "__main__":
    run()
