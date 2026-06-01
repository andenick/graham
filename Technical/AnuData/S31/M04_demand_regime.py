#!/usr/bin/env python3
"""
M04: Bhaduri-Marglin demand regime test.

Estimates investment and saving functions to determine whether the
US economy is profit-led or wage-led.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base_clean.parquet"
FRED_MACRO = Path(__file__).parent.parent / "S01" / "data" / "fred_macro.parquet"
MIN_YEAR = 2008


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    df = df[df["fiscal_year"] >= MIN_YEAR].copy()
    df = df.dropna(subset=["roa", "total_assets", "revenue"])
    df = df[df["total_assets"] > 0]
    print(f"Loaded {len(df):,} rows")

    # Aggregate annual series
    agg_data = []
    for year, grp in df.groupby("fiscal_year"):
        ta = grp["total_assets"].fillna(0)
        total_ta = ta.sum()
        total_rev = grp["revenue"].fillna(0).sum()
        if total_ta == 0 or total_rev == 0:
            continue

        sga = grp["sga_expense"].fillna(0).sum()
        profit_share = 1 - (sga / total_rev) if total_rev > 0 else np.nan
        cap_util = total_rev / total_ta
        inv_rate = grp["capital_expenditures"].fillna(0).abs().sum() / total_ta
        save_rate = grp["retained_earnings"].fillna(0).sum() / total_ta if "retained_earnings" in grp.columns else np.nan

        agg_data.append({
            "fiscal_year": year,
            "profit_share": profit_share,
            "capacity_utilization": cap_util,
            "investment_rate": inv_rate,
            "saving_rate": save_rate,
            "n_firms": grp["cik"].nunique(),
        })

    agg = pd.DataFrame(agg_data).sort_values("fiscal_year")
    print(f"Aggregate series: {len(agg)} years")

    # Load FRED
    if FRED_MACRO.exists():
        fred = pd.read_parquet(FRED_MACRO)
        year_col = "year" if "year" in fred.columns else "fiscal_year"
        if year_col in fred.columns:
            for col in ["fed_funds_rate", "gdp_deflator"]:
                if col in fred.columns:
                    f_merge = fred[[year_col, col]].dropna().drop_duplicates(year_col)
                    f_merge.columns = ["fiscal_year", col]
                    agg = agg.merge(f_merge, on="fiscal_year", how="left")

    # --- Investment Function ---
    print("\n=== Investment Function: g_I = f(π, u) ===")
    inv_data = agg.dropna(subset=["investment_rate", "profit_share", "capacity_utilization"])
    if len(inv_data) > 8:
        X = sm.add_constant(inv_data[["profit_share", "capacity_utilization"]])
        m_inv = sm.OLS(inv_data["investment_rate"], X).fit()
        alpha1 = m_inv.params["profit_share"]
        alpha2 = m_inv.params["capacity_utilization"]
        print(f"  α₁ (profit share → investment): {alpha1:.6f} (p={m_inv.pvalues['profit_share']:.4f})")
        print(f"  α₂ (utilization → investment):  {alpha2:.6f} (p={m_inv.pvalues['capacity_utilization']:.4f})")
        print(f"  R² = {m_inv.rsquared:.4f}")
    else:
        alpha1 = np.nan
        print("  Insufficient data")

    # --- Saving Function ---
    print("\n=== Saving Function: g_S = f(π, u) ===")
    save_data = agg.dropna(subset=["saving_rate", "profit_share", "capacity_utilization"])
    if len(save_data) > 8:
        X = sm.add_constant(save_data[["profit_share", "capacity_utilization"]])
        m_save = sm.OLS(save_data["saving_rate"], X).fit()
        beta1 = m_save.params["profit_share"]
        beta2 = m_save.params["capacity_utilization"]
        print(f"  β₁ (profit share → saving):    {beta1:.6f} (p={m_save.pvalues['profit_share']:.4f})")
        print(f"  β₂ (utilization → saving):     {beta2:.6f} (p={m_save.pvalues['capacity_utilization']:.4f})")
    else:
        beta1 = np.nan
        print("  Insufficient data")

    # --- Regime Identification ---
    print("\n=== Demand Regime ===")
    if pd.notna(alpha1) and pd.notna(beta1):
        net_effect = alpha1 - beta1
        print(f"  Investment effect (α₁): {alpha1:+.6f}")
        print(f"  Saving effect (β₁):    {beta1:+.6f}")
        print(f"  Net (α₁ - β₁):         {net_effect:+.6f}")
        if net_effect > 0:
            print("  → PROFIT-LED: higher profit share boosts demand (investment > saving)")
        else:
            print("  → WAGE-LED: higher profit share reduces demand (saving > investment)")
    else:
        net_effect = np.nan

    # --- Firm-Level Test ---
    print("\n=== Firm-Level Profit Share → Investment ===")
    df["profit_share_firm"] = 1 - (df["sga_expense"].fillna(0) / df["revenue"].where(df["revenue"] > 0))
    df["inv_rate_firm"] = df["capital_expenditures"].fillna(0).abs() / df["total_assets"]
    df["log_assets"] = np.log(df["total_assets"].clip(lower=1))
    df["rev_growth"] = df.groupby("cik")["revenue"].pct_change()

    for col in ["profit_share_firm", "inv_rate_firm", "rev_growth"]:
        if col in df.columns:
            lo, hi = df[col].dropna().quantile(0.01), df[col].dropna().quantile(0.99)
            df[col] = df[col].clip(lo, hi)

    firm_data = df.dropna(subset=["inv_rate_firm", "profit_share_firm", "log_assets"])
    if len(firm_data) > 1000:
        # Entity-demeaned
        for col in ["inv_rate_firm", "profit_share_firm", "log_assets"]:
            firm_data[col] = firm_data[col] - firm_data.groupby("cik")[col].transform("mean")

        X = sm.add_constant(firm_data[["profit_share_firm", "log_assets"]])
        m = sm.OLS(firm_data["inv_rate_firm"], X).fit(cov_type="HC1")
        print(f"  β(profit_share → investment, within-firm): {m.params['profit_share_firm']:.6f} (p={m.pvalues['profit_share_firm']:.4f})")

    # --- Rolling Window ---
    print("\n=== Historical Regime Evolution (10-year windows) ===")
    window = 10
    rolling_results = []
    years = sorted(agg["fiscal_year"].unique())
    for end_idx in range(window, len(years) + 1):
        w = agg.iloc[end_idx - window:end_idx]
        w_data = w.dropna(subset=["investment_rate", "profit_share", "capacity_utilization"])
        if len(w_data) < 8:
            continue
        try:
            X = sm.add_constant(w_data[["profit_share", "capacity_utilization"]])
            m = sm.OLS(w_data["investment_rate"], X).fit()
            rolling_results.append({
                "end_year": years[end_idx - 1],
                "alpha1": round(m.params["profit_share"], 6),
                "regime": "profit-led" if m.params["profit_share"] > 0 else "wage-led",
            })
        except Exception:
            pass

    if rolling_results:
        for r in rolling_results:
            print(f"  ...{int(r['end_year'])}: α₁={r['alpha1']:+.6f} ({r['regime']})")

    # Save
    regime_result = {
        "alpha1_investment": round(alpha1, 6) if pd.notna(alpha1) else np.nan,
        "beta1_saving": round(beta1, 6) if pd.notna(beta1) else np.nan,
        "net_effect": round(net_effect, 6) if pd.notna(net_effect) else np.nan,
        "regime": "profit-led" if pd.notna(net_effect) and net_effect > 0 else "wage-led",
    }
    pd.DataFrame([regime_result]).to_csv(DATA_DIR / "M04_demand_regime.csv", index=False)
    print(f"\nSaved: M04_demand_regime.csv")

    if rolling_results:
        pd.DataFrame(rolling_results).to_csv(DATA_DIR / "M04_regime_identification.csv", index=False)
        print(f"Saved: M04_regime_identification.csv")


if __name__ == "__main__":
    run()
