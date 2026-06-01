#!/usr/bin/env python3
"""
M05: Rate of profit on new investment — marginal vs average.

Tests Shaikh's distinction: if marginal rates fall faster than average,
investment incentives are worse than aggregate profitability suggests.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base_clean.parquet"
MIN_YEAR = 2008


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    df = df[df["fiscal_year"] >= MIN_YEAR].copy()
    df = df.dropna(subset=["operating_income", "capital_stock_pi", "capital_expenditures"])
    df = df[(df["capital_stock_pi"] > 0) & (df["total_assets"] > 0)]
    df = df.sort_values(["cik", "fiscal_year"])
    print(f"Loaded {len(df):,} rows")

    # Average profit rate (already exists as profit_rate_pi)
    df["r_average"] = df["operating_income"] / df["capital_stock_pi"]

    # Marginal: incremental return on new capital
    df["d_oi"] = df.groupby("cik")["operating_income"].diff()
    df["d_k"] = df.groupby("cik")["capital_stock_pi"].diff()
    df["capex_abs"] = df["capital_expenditures"].abs()

    # 1-year marginal rate
    df["r_marginal_1yr"] = df["d_oi"] / df["capex_abs"].where(df["capex_abs"] > 0)

    # 3-year marginal rate (smoother)
    df["d_oi_3yr"] = df.groupby("cik")["operating_income"].diff(3)
    capex_3yr = df.groupby("cik")["capex_abs"].transform(lambda x: x.rolling(3, min_periods=2).sum())
    df["r_marginal_3yr"] = df["d_oi_3yr"] / capex_3yr.where(capex_3yr > 0)

    # Winsorize
    for col in ["r_average", "r_marginal_1yr", "r_marginal_3yr"]:
        vals = df[col].dropna()
        if len(vals) > 100:
            lo, hi = vals.quantile(0.02), vals.quantile(0.98)
            df[col] = df[col].clip(lo, hi)

    # --- Aggregate Comparison ---
    print("\n=== Average vs Marginal Profit Rate (Aggregate) ===")
    annual = df.groupby("fiscal_year").agg(
        r_avg_median=("r_average", "median"),
        r_avg_weighted=("r_average", lambda x: np.average(x.dropna(), weights=df.loc[x.index, "capital_stock_pi"].fillna(1))),
        r_marg_median=("r_marginal_3yr", "median"),
        n_firms=("cik", "nunique"),
    ).reset_index()

    for _, row in annual.iterrows():
        gap = row["r_avg_median"] - row["r_marg_median"] if pd.notna(row["r_marg_median"]) else np.nan
        gap_str = f"gap={gap:+.4f}" if pd.notna(gap) else "gap=N/A"
        print(f"  {int(row['fiscal_year'])}: r_avg={row['r_avg_median']:.4f}, r_marg={row['r_marg_median']:.4f}, {gap_str}")

    # Trend test: is r_marginal declining faster than r_average?
    trend_data = annual.dropna(subset=["r_marg_median"])
    if len(trend_data) > 5:
        X = sm.add_constant(trend_data["fiscal_year"])

        m_avg = sm.OLS(trend_data["r_avg_median"], X).fit()
        m_marg = sm.OLS(trend_data["r_marg_median"], X).fit()

        print(f"\n  r_average trend: {m_avg.params['fiscal_year']:.6f}/yr (p={m_avg.pvalues['fiscal_year']:.4f})")
        print(f"  r_marginal trend: {m_marg.params['fiscal_year']:.6f}/yr (p={m_marg.pvalues['fiscal_year']:.4f})")

        if m_marg.params["fiscal_year"] < m_avg.params["fiscal_year"]:
            print("  → MARGINAL FALLING FASTER than average (investment incentives declining)")
        else:
            print("  → Marginal NOT falling faster (incentives stable relative to average)")

    # --- MEC with PIM Capital ---
    print("\n=== MEC Schedule (PIM Capital) ===")
    # Compare to F06 which used total_assets
    wacc_path = Path(__file__).parent.parent / "S10" / "data" / "F04_firm_wacc.csv"
    if wacc_path.exists():
        wacc = pd.read_csv(wacc_path, dtype={"cik": str})
        wacc["cik"] = wacc["cik"].str.zfill(10)
        df_mec = df.merge(wacc[["cik", "fiscal_year", "wacc"]], on=["cik", "fiscal_year"], how="left")
        df_mec["mec_gap_pi"] = df_mec["r_average"] - df_mec["wacc"]
        df_mec["should_invest_pi"] = df_mec["mec_gap_pi"] > 0

        for year in [2008, 2015, 2020, 2024]:
            yr = df_mec[df_mec["fiscal_year"] == year]
            if len(yr) > 0:
                pct = yr["should_invest_pi"].mean() * 100 if yr["should_invest_pi"].notna().sum() > 0 else np.nan
                print(f"  {year}: MEC > WACC for {pct:.1f}% of firms (PIM capital)")

    # --- Sector Decomposition ---
    print("\n=== Marginal Rate by Sector (2020+) ===")
    recent = df[df["fiscal_year"] >= 2020]
    sector_rates = recent.groupby("sector").agg(
        r_avg=("r_average", "median"),
        r_marg=("r_marginal_3yr", "median"),
        n_firms=("cik", "nunique"),
    ).reset_index()
    sector_rates["gap"] = sector_rates["r_avg"] - sector_rates["r_marg"]
    sector_rates = sector_rates.sort_values("gap", ascending=False)

    for _, row in sector_rates.iterrows():
        print(f"  {row['sector'][:30]:30s}: r_avg={row['r_avg']:.4f}, r_marg={row['r_marg']:.4f}, gap={row['gap']:+.4f}")

    # --- Equalization Test ---
    print("\n=== Marginal vs Average Equalization ===")
    sector_std = recent.groupby("sector").agg(
        avg_std=("r_average", "std"),
        marg_std=("r_marginal_3yr", "std"),
    ).reset_index()
    avg_disp = sector_rates["r_avg"].std()
    marg_disp = sector_rates["r_marg"].std()
    print(f"  Cross-sector dispersion (r_avg): {avg_disp:.4f}")
    print(f"  Cross-sector dispersion (r_marg): {marg_disp:.4f}")
    if marg_disp < avg_disp:
        print("  → MARGINAL MORE EQUALIZED (Shaikh: regulating rate converges more)")
    else:
        print("  → Average more equalized")

    # Save
    output = df[["cik", "fiscal_year", "r_average", "r_marginal_1yr", "r_marginal_3yr", "sector"]].copy()
    output.to_csv(DATA_DIR / "M05_marginal_rates.csv", index=False)
    print(f"\nSaved: M05_marginal_rates.csv ({len(output):,} rows)")

    annual.to_csv(DATA_DIR / "M05_avg_vs_marginal.csv", index=False)
    print(f"Saved: M05_avg_vs_marginal.csv")


if __name__ == "__main__":
    run()
