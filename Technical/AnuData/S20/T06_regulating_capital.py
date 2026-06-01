#!/usr/bin/env python3
"""
T06: Regulating Capital Identification — Shaikh Ch. 7.

The regulating capital is the modal technique whose cost sets the production
price. Profit rates equalize to the regulating rate, not the sector average.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base_clean.parquet"
MIN_YEAR = 2008


def identify_regulating_capitals(df: pd.DataFrame) -> pd.DataFrame:
    """Find the regulating capital (modal technique) per sector-year."""
    results = []

    for (sector, year), grp in df.groupby(["sector", "fiscal_year"]):
        if len(grp) < 20:
            continue

        # Unit cost = total cost / revenue
        grp = grp.copy()
        total_cost = grp["cost_of_revenue"].fillna(0) + grp["sga_expense"].fillna(0)
        rev = grp["revenue"].fillna(0)
        grp["unit_cost"] = np.where(rev > 0, total_cost / rev, np.nan)
        grp = grp.dropna(subset=["unit_cost", "roa"])

        if len(grp) < 10:
            continue

        # Regulating capitals: firms near median unit cost (±0.5 SD)
        uc_median = grp["unit_cost"].median()
        uc_std = grp["unit_cost"].std()
        if uc_std == 0 or pd.isna(uc_std):
            continue

        regulating_mask = (grp["unit_cost"] >= uc_median - 0.5 * uc_std) & \
                          (grp["unit_cost"] <= uc_median + 0.5 * uc_std)
        regulating = grp[regulating_mask]

        if len(regulating) < 3:
            continue

        # Weighted average ROA of regulating capitals
        ta = regulating["total_assets"]
        w = ta / ta.sum() if ta.sum() > 0 else ta * 0
        reg_rate = (regulating["roa"] * w).sum()

        # Compare to sector average and asset-weighted average
        ta_all = grp["total_assets"]
        w_all = ta_all / ta_all.sum() if ta_all.sum() > 0 else ta_all * 0
        avg_rate = grp["roa"].mean()
        weighted_avg_rate = (grp["roa"] * w_all).sum()

        results.append({
            "sector": sector,
            "fiscal_year": year,
            "n_firms": len(grp),
            "n_regulating": len(regulating),
            "pct_regulating": round(len(regulating) / len(grp) * 100, 1),
            "regulating_rate": round(reg_rate, 4),
            "simple_avg_rate": round(avg_rate, 4),
            "weighted_avg_rate": round(weighted_avg_rate, 4),
            "reg_vs_avg_gap": round(reg_rate - avg_rate, 4),
            "unit_cost_median": round(uc_median, 4),
            "unit_cost_std": round(uc_std, 4),
        })

    return pd.DataFrame(results)


def capital_flow_test(df: pd.DataFrame, reg_df: pd.DataFrame) -> pd.DataFrame:
    """Test: do capital flows respond to deviations from regulating rate?"""
    # Merge regulating rates
    df = df.merge(
        reg_df[["sector", "fiscal_year", "regulating_rate", "simple_avg_rate"]],
        on=["sector", "fiscal_year"], how="left"
    )

    # Deviation from regulating rate
    df["dev_from_reg"] = df["roa"] - df["regulating_rate"]
    df["dev_from_avg"] = df["roa"] - df["simple_avg_rate"]

    # Investment growth
    df = df.sort_values(["cik", "fiscal_year"])
    capex = df["capital_expenditures"].fillna(0).abs()
    df["inv_growth"] = df.groupby("cik")[lambda x: capex].transform(
        lambda x: x.pct_change()
    ) if False else np.nan

    # Use investment GROWTH (% change in capex) — more responsive to profit signals than levels
    df["inv_rate"] = capex / df["total_assets"].where(df["total_assets"] > 0)
    df["inv_growth"] = df.groupby("cik")[lambda x: capex].transform(lambda x: x.pct_change()).shift(-1) if False else np.nan
    # Simpler approach:
    capex_series = df.groupby("cik")["capital_expenditures"].shift(-1).abs()
    df["inv_growth"] = (capex_series - capex) / capex.where(capex > 0)
    df["inv_growth"] = df["inv_growth"].clip(-2, 5)

    reg_data = df.dropna(subset=["dev_from_reg", "dev_from_avg", "inv_growth"]).copy()
    if len(reg_data) < 100:
        return pd.DataFrame()

    # Winsorize
    for col in ["dev_from_reg", "dev_from_avg", "inv_growth"]:
        lo, hi = reg_data[col].quantile(0.01), reg_data[col].quantile(0.99)
        reg_data[col] = reg_data[col].clip(lo, hi)

    results = []

    # Model 1: deviation from regulating rate
    X1 = sm.add_constant(reg_data[["dev_from_reg"]])
    m1 = sm.OLS(reg_data["inv_growth"], X1).fit(cov_type="HC1")
    results.append({
        "model": "vs_regulating_rate",
        "beta": round(m1.params["dev_from_reg"], 4),
        "se": round(m1.bse["dev_from_reg"], 4),
        "pvalue": round(m1.pvalues["dev_from_reg"], 4),
        "r2": round(m1.rsquared, 4),
        "n_obs": int(m1.nobs),
    })

    # Model 2: deviation from sector average
    X2 = sm.add_constant(reg_data[["dev_from_avg"]])
    m2 = sm.OLS(reg_data["inv_growth"], X2).fit(cov_type="HC1")
    results.append({
        "model": "vs_sector_average",
        "beta": round(m2.params["dev_from_avg"], 4),
        "se": round(m2.bse["dev_from_avg"], 4),
        "pvalue": round(m2.pvalues["dev_from_avg"], 4),
        "r2": round(m2.rsquared, 4),
        "n_obs": int(m2.nobs),
    })

    return pd.DataFrame(results)


def compute_production_prices(df: pd.DataFrame, reg_df: pd.DataFrame) -> pd.DataFrame:
    """Compute production prices = unit_cost_regulating × (1 + r_general)."""
    # General rate of profit (economy-wide)
    general_rate = df.groupby("fiscal_year").apply(
        lambda g: (g["roa"] * g["total_assets"]).sum() / g["total_assets"].sum()
    ).reset_index()
    general_rate.columns = ["fiscal_year", "general_rate"]

    pp = reg_df.merge(general_rate, on="fiscal_year", how="left")
    pp["production_price"] = pp["unit_cost_median"] * (1 + pp["general_rate"])
    pp["market_price_proxy"] = 1.0  # revenue / quantity ≈ 1 by construction (unit_cost is cost/revenue)
    pp["price_cost_margin"] = pp["market_price_proxy"] - pp["unit_cost_median"]

    return pp[["sector", "fiscal_year", "unit_cost_median", "general_rate",
               "production_price", "regulating_rate", "price_cost_margin"]]


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    df = df[df["fiscal_year"] >= MIN_YEAR].copy()
    df = df.dropna(subset=["total_assets", "revenue", "roa"])
    df = df[df["total_assets"] > 0]
    print(f"Loaded {len(df):,} records, {df['cik'].nunique():,} firms")

    # Identify regulating capitals
    print("\n=== Identifying Regulating Capitals ===")
    reg = identify_regulating_capitals(df)
    reg.to_csv(DATA_DIR / "T06_regulating_capitals.csv", index=False)
    print(f"Saved: T06_regulating_capitals.csv ({len(reg)} sector-years)")

    # Summary
    recent = reg[reg["fiscal_year"] >= 2020]
    if not recent.empty:
        print(f"\nRecent regulating vs average rates (2020+):")
        for sector in sorted(recent["sector"].unique()):
            s = recent[recent["sector"] == sector]
            print(f"  {sector[:25]:25s}: reg={s['regulating_rate'].mean():.3f}, avg={s['simple_avg_rate'].mean():.3f}, gap={s['reg_vs_avg_gap'].mean():+.3f}")

    # Capital flow test
    print("\n=== Capital Flow Test (Shaikh) ===")
    flow_results = capital_flow_test(df, reg)
    if not flow_results.empty:
        flow_results.to_csv(DATA_DIR / "T06_capital_flow_test.csv", index=False)
        for _, row in flow_results.iterrows():
            print(f"  {row['model']}: β={row['beta']:.4f}, p={row['pvalue']:.4f}, R²={row['r2']:.4f}")
        # Which is better?
        reg_r2 = flow_results.loc[flow_results["model"] == "vs_regulating_rate", "r2"].values
        avg_r2 = flow_results.loc[flow_results["model"] == "vs_sector_average", "r2"].values
        if len(reg_r2) > 0 and len(avg_r2) > 0:
            if reg_r2[0] > avg_r2[0]:
                print(f"  → Regulating rate is BETTER signal for capital flows (Shaikh confirmed)")
            else:
                print(f"  → Sector average is better signal (Shaikh refinement not supported)")

    # Production prices
    print("\n=== Production Prices ===")
    pp = compute_production_prices(df, reg)
    pp.to_csv(DATA_DIR / "T06_production_prices.csv", index=False)
    print(f"Saved: T06_production_prices.csv ({len(pp)} records)")


if __name__ == "__main__":
    run()
