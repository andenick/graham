#!/usr/bin/env python3
"""
M02: Gross Output vs Value Added TFP — tests whether P02 size dominance is artifact.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base_clean.parquet"
MIN_YEAR = 2008
MIN_OBS = 200
POLY_DEGREE = 3


def estimate_va_tfp(data, sic):
    d = data.copy()
    d["log_va"] = np.log(d["value_added"].clip(lower=1))
    d["log_l"] = np.log(d["sga_expense"].clip(lower=1))
    d["log_k"] = np.log(d["capital_stock_pi"].clip(lower=1))
    for col in ["log_va", "log_l", "log_k"]:
        lo, hi = d[col].quantile(0.01), d[col].quantile(0.99)
        d[col] = d[col].clip(lo, hi)

    X = sm.add_constant(d[["log_l", "log_k"]])
    m = sm.OLS(d["log_va"], X).fit()
    d["tfp_va"] = m.resid
    return d[["cik", "fiscal_year", "tfp_va"]], {"sic_2digit": sic, "beta_l_va": round(m.params["log_l"], 4),
              "beta_k_va": round(m.params["log_k"], 4), "r2_va": round(m.rsquared, 4), "n_obs": len(d)}


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    df = df[df["fiscal_year"] >= MIN_YEAR].copy()
    required = ["value_added", "sga_expense", "capital_stock_pi", "sic_2digit"]
    df = df.dropna(subset=required)
    df = df[(df["value_added"] > 0) & (df["sga_expense"] > 0) & (df["capital_stock_pi"] > 0)]
    print(f"Loaded {len(df):,} rows with VA + labor + capital")

    industries = df["sic_2digit"].value_counts()
    eligible = industries[industries >= MIN_OBS]
    print(f"Estimating VA-TFP for {len(eligible)} industries")

    all_tfp = []
    all_params = []
    for sic in sorted(eligible.index):
        ind_data = df[df["sic_2digit"] == sic]
        tfp_df, params = estimate_va_tfp(ind_data, int(sic))
        if not tfp_df.empty:
            all_tfp.append(tfp_df)
            all_params.append(params)

    if not all_tfp:
        print("No VA-TFP estimates")
        return

    tfp_va = pd.concat(all_tfp, ignore_index=True)
    params_df = pd.DataFrame(all_params)

    # Winsorize
    lo, hi = tfp_va["tfp_va"].quantile(0.01), tfp_va["tfp_va"].quantile(0.99)
    tfp_va["tfp_va"] = tfp_va["tfp_va"].clip(lo, hi)

    print(f"\nVA-TFP: {len(tfp_va):,} firm-years, {len(params_df)} industries")
    print(f"  Median β_L(VA): {params_df['beta_l_va'].median():.3f}")
    print(f"  Median β_K(VA): {params_df['beta_k_va'].median():.3f}")

    # Compare GO-TFP vs VA-TFP
    panel = pd.read_parquet(BASE)
    comparison = tfp_va.merge(panel[["cik", "fiscal_year", "tfp_lp", "roa"]].dropna(subset=["tfp_lp"]),
                               on=["cik", "fiscal_year"], how="inner")
    if len(comparison) > 100:
        corr = comparison["tfp_va"].corr(comparison["tfp_lp"])
        print(f"\n  GO-TFP vs VA-TFP correlation: {corr:.4f}")

        # Which explains more ROA variance?
        for tfp_col, label in [("tfp_lp", "GO-TFP"), ("tfp_va", "VA-TFP")]:
            X = sm.add_constant(comparison[[tfp_col, "roa"]].dropna()[[tfp_col]])
            y = comparison[[tfp_col, "roa"]].dropna()["roa"]
            if len(y) > 50:
                m = sm.OLS(y, X).fit()
                print(f"  {label} → ROA: R²={m.rsquared:.4f}, β={m.params[tfp_col]:.6f}")

    # Revised decomposition with VA-TFP
    print("\n=== Revised Decomposition ===")
    merged = panel.merge(tfp_va, on=["cik", "fiscal_year"], how="left")
    merged = merged.dropna(subset=["roa", "total_assets"])
    merged = merged[merged["total_assets"] > 0]
    merged["log_assets"] = np.log(merged["total_assets"].clip(lower=1))

    decomp_data = merged.dropna(subset=["roa", "tfp_va", "log_assets"])
    if len(decomp_data) > 500:
        X = sm.add_constant(decomp_data[["tfp_va", "log_assets"]])
        m = sm.OLS(decomp_data["roa"], X).fit(cov_type="HC1")
        print(f"  ROA = f(tfp_va, log_assets)")
        print(f"    β(tfp_va) = {m.params['tfp_va']:.6f} (p={m.pvalues['tfp_va']:.4f})")
        print(f"    β(log_assets) = {m.params['log_assets']:.6f} (p={m.pvalues['log_assets']:.4f})")
        print(f"    R² = {m.rsquared:.4f}")

        # Partial R2
        m_no_tfp = sm.OLS(decomp_data["roa"], sm.add_constant(decomp_data[["log_assets"]])).fit()
        m_no_size = sm.OLS(decomp_data["roa"], sm.add_constant(decomp_data[["tfp_va"]])).fit()
        pr2_tfp = m.rsquared - m_no_tfp.rsquared
        pr2_size = m.rsquared - m_no_size.rsquared
        total = pr2_tfp + pr2_size
        print(f"\n  Partial R² (VA-TFP): {pr2_tfp:.4f} ({pr2_tfp/total*100:.1f}% of explained)")
        print(f"  Partial R² (size):   {pr2_size:.4f} ({pr2_size/total*100:.1f}% of explained)")

        if pr2_tfp > pr2_size * 0.1:
            print("  → VA-TFP contributes meaningfully (GO-TFP size dominance was partly materials artifact)")
        else:
            print("  → Size still dominates even with VA-TFP (genuine size effect)")

    tfp_va.to_csv(DATA_DIR / "M02_go_vs_va_tfp.csv", index=False)
    params_df.to_csv(DATA_DIR / "M02_tfp_comparison.csv", index=False)
    print(f"\nSaved: M02_go_vs_va_tfp.csv ({len(tfp_va):,}), M02_tfp_comparison.csv")


if __name__ == "__main__":
    run()
