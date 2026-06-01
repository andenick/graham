#!/usr/bin/env python3
"""
G04: Inequality Decomposition via DuPont.

Decomposes ROE inequality (Gini) into contributions from margin,
turnover, and leverage inequality.
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base.parquet"
MIN_YEAR = 2008


def gini(values: pd.Series) -> float:
    v = values.dropna().values
    v = v[v > 0]
    if len(v) < 10:
        return np.nan
    v = np.sort(v)
    n = len(v)
    index = np.arange(1, n + 1)
    return (2 * np.sum(index * v) - (n + 1) * np.sum(v)) / (n * np.sum(v))


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    df = df[(df["fiscal_year"] >= MIN_YEAR) & (df["sector"] != "Unknown")].copy()
    df = df.dropna(subset=["net_income", "revenue", "total_assets", "stockholders_equity"])
    df = df[(df["revenue"] > 0) & (df["total_assets"] > 0) & (df["stockholders_equity"].abs() > 0)]
    print(f"Working set: {len(df):,} records")

    df["margin"] = df["net_income"] / df["revenue"]
    df["turnover"] = df["revenue"] / df["total_assets"]
    df["leverage"] = df["total_assets"] / df["stockholders_equity"]
    df["roe_dupont"] = df["margin"] * df["turnover"] * df["leverage"]

    for col in ["margin", "turnover", "leverage", "roe_dupont"]:
        lo, hi = df[col].quantile(0.01), df[col].quantile(0.99)
        df[col] = df[col].clip(lo, hi)

    # Component Ginis by year
    results = []
    for year, grp in df.groupby("fiscal_year"):
        if len(grp) < 100:
            continue

        # Revenue Gini (size inequality)
        g_revenue = gini(grp["revenue"])

        # DuPont component Ginis (use absolute values for Gini)
        g_margin = gini(grp["margin"].abs())
        g_turnover = gini(grp["turnover"])
        g_leverage = gini(grp["leverage"].abs())
        g_roe = gini(grp["roe_dupont"].abs())

        # Variance decomposition (simpler than Shapley, more robust)
        log_roe = np.log(grp["roe_dupont"].abs().clip(lower=1e-10))
        log_m = np.log(grp["margin"].abs().clip(lower=1e-10))
        log_t = np.log(grp["turnover"].clip(lower=1e-10))
        log_l = np.log(grp["leverage"].abs().clip(lower=1e-10))

        var_total = log_roe.var()
        if var_total > 0:
            # Contribution = Cov(log_component, log_ROE) / Var(log_ROE)
            margin_share = np.cov(log_m, log_roe)[0, 1] / var_total
            turnover_share = np.cov(log_t, log_roe)[0, 1] / var_total
            leverage_share = np.cov(log_l, log_roe)[0, 1] / var_total
        else:
            margin_share = turnover_share = leverage_share = np.nan

        # Size quartile DuPont comparison
        rev_q = pd.qcut(grp["revenue"], 4, labels=["Q1", "Q2", "Q3", "Q4"], duplicates="drop")
        q1 = grp[rev_q == "Q1"]
        q4 = grp[rev_q == "Q4"]

        results.append({
            "fiscal_year": year,
            "n_firms": len(grp),
            "gini_revenue": g_revenue,
            "gini_margin": g_margin,
            "gini_turnover": g_turnover,
            "gini_leverage": g_leverage,
            "gini_roe": g_roe,
            "margin_contribution": margin_share,
            "turnover_contribution": turnover_share,
            "leverage_contribution": leverage_share,
            "q1_margin": q1["margin"].median() if len(q1) > 10 else np.nan,
            "q4_margin": q4["margin"].median() if len(q4) > 10 else np.nan,
            "q1_turnover": q1["turnover"].median() if len(q1) > 10 else np.nan,
            "q4_turnover": q4["turnover"].median() if len(q4) > 10 else np.nan,
            "q1_leverage": q1["leverage"].median() if len(q1) > 10 else np.nan,
            "q4_leverage": q4["leverage"].median() if len(q4) > 10 else np.nan,
        })

    out = pd.DataFrame(results)
    path = DATA_DIR / "G04_inequality_decomposition.csv"
    out.to_csv(path, index=False)
    print(f"Saved: {path} ({len(out):,} rows)")

    # Summary
    recent = out[out["fiscal_year"] >= 2020]
    if not recent.empty:
        print(f"\n--- Inequality Decomposition (2020+) ---")
        print(f"  Gini(Revenue):  {recent['gini_revenue'].median():.3f}")
        print(f"  Gini(Margin):   {recent['gini_margin'].median():.3f}")
        print(f"  Gini(Turnover): {recent['gini_turnover'].median():.3f}")
        print(f"  Gini(Leverage): {recent['gini_leverage'].median():.3f}")
        print(f"  Gini(ROE):      {recent['gini_roe'].median():.3f}")

        print(f"\n  ROE Variance Decomposition:")
        print(f"    Margin contribution:   {recent['margin_contribution'].median():.1%}")
        print(f"    Turnover contribution: {recent['turnover_contribution'].median():.1%}")
        print(f"    Leverage contribution: {recent['leverage_contribution'].median():.1%}")

        print(f"\n  Q1 (small) vs Q4 (large) DuPont:")
        print(f"    Margin:   Q1={recent['q1_margin'].median():.3f}  Q4={recent['q4_margin'].median():.3f}")
        print(f"    Turnover: Q1={recent['q1_turnover'].median():.3f}  Q4={recent['q4_turnover'].median():.3f}")
        print(f"    Leverage: Q1={recent['q1_leverage'].median():.2f}  Q4={recent['q4_leverage'].median():.2f}")


if __name__ == "__main__":
    run()
