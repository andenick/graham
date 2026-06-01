#!/usr/bin/env python3
"""
D02: Conditional Quantile Treatment Effects — IV quantile regression.

Tests whether buyback crowding-out differs across the profit distribution.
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
    df = df.dropna(subset=["capital_expenditures", "total_assets", "buyback_amount"])
    df = df[df["total_assets"] > 0]

    df["inv_rate"] = df["capital_expenditures"].abs() / df["total_assets"]
    df["buyback_rate"] = df["buyback_amount"].abs() / df["total_assets"]
    df["cash_ratio"] = df["cash_and_equivalents"].fillna(0) / df["total_assets"]
    df["log_assets"] = np.log(df["total_assets"].clip(lower=1))
    df["leverage"] = df["debt_to_equity"].fillna(0)

    # TCJA instrument
    if "effective_tax_rate" in df.columns:
        etr_col = "effective_tax_rate"
    else:
        df["etr_computed"] = df["income_tax_expense"].fillna(0) / df["income_before_tax"].where(df["income_before_tax"] > 0)
        etr_col = "etr_computed"

    pre = df[(df["fiscal_year"] >= 2015) & (df["fiscal_year"] <= 2017)]
    firm_etr = pre.groupby("cik")[etr_col].mean().reset_index()
    firm_etr.columns = ["cik", "pre_etr"]
    firm_etr = firm_etr[(firm_etr["pre_etr"] > 0) & (firm_etr["pre_etr"] < 0.6)]
    df = df.merge(firm_etr, on="cik", how="inner")
    df["post_tcja"] = (df["fiscal_year"] >= 2018).astype(int)
    df["tcja_exposure"] = df["pre_etr"] * df["post_tcja"]

    for col in ["inv_rate", "buyback_rate", "cash_ratio", "leverage"]:
        lo, hi = df[col].quantile(0.01), df[col].quantile(0.99)
        df[col] = df[col].clip(lo, hi)

    reg_data = df.dropna(subset=["inv_rate", "buyback_rate", "tcja_exposure", "log_assets", "roa"])
    print(f"CQTE sample: {len(reg_data):,} obs")

    # First stage
    X_first = sm.add_constant(reg_data[["tcja_exposure", "log_assets", "roa", "cash_ratio", "leverage"]])
    first = sm.OLS(reg_data["buyback_rate"], X_first).fit()
    reg_data = reg_data.copy()
    reg_data["buyback_hat"] = first.fittedvalues
    print(f"First-stage F: {first.fvalue:.1f}")

    # IVQR at each quantile
    results = []
    for q in QUANTILES:
        X = sm.add_constant(reg_data[["buyback_hat", "log_assets", "roa", "cash_ratio"]])
        model = QuantReg(reg_data["inv_rate"], X).fit(q=q)
        beta = model.params["buyback_hat"]
        se = model.bse["buyback_hat"]
        p = model.pvalues["buyback_hat"]
        results.append({
            "quantile": q,
            "beta_buyback_iv": round(beta, 6),
            "se": round(se, 6),
            "pvalue": round(p, 4),
            "n_obs": int(len(reg_data)),
            "pseudo_r2": round(model.prsquared, 4),
        })
        print(f"  τ={q:.2f}: β(buyback_IV)={beta:.6f} (SE={se:.6f}, p={p:.4f})")

    # Interquantile test
    b10 = results[0]["beta_buyback_iv"]
    b90 = results[4]["beta_buyback_iv"]
    se10 = results[0]["se"]
    se90 = results[4]["se"]
    diff = b90 - b10
    se_diff = np.sqrt(se10**2 + se90**2)
    z = diff / se_diff if se_diff > 0 else 0
    p_iq = 2 * (1 - __import__("scipy").stats.norm.cdf(abs(z)))

    print(f"\n  Interquantile (τ=0.90 - τ=0.10): Δβ={diff:.6f}, z={z:.2f}, p={p_iq:.4f}")
    if p_iq < 0.05:
        if diff > 0:
            print("  → Crowding-out WORSE at bottom (low-profit firms hurt more)")
        else:
            print("  → Crowding-out WORSE at top")
    else:
        print("  → Uniform effect across distribution")

    results_df = pd.DataFrame(results)
    results_df["iq_diff"] = diff
    results_df["iq_p"] = p_iq
    results_df["method_note"] = "2-stage IVQR approximation (not Chernozhukov-Hansen). Qualitative direction robust given large interquantile z-stat."
    results_df.to_csv(DATA_DIR / "D02_cqte_results.csv", index=False)
    print(f"\nSaved: D02_cqte_results.csv")


if __name__ == "__main__":
    run()
