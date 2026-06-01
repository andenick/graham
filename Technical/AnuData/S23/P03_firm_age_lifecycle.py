#!/usr/bin/env python3
"""
P03: Firm age lifecycle — compute firm age, test Jovanovic learning model,
zombie-age interaction, cohort scarring effects.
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
    print(f"Loaded {len(df):,} rows, {df['cik'].nunique():,} firms")

    # Compute firm age
    first_year = df.groupby("cik")["fiscal_year"].min().reset_index()
    first_year.columns = ["cik", "first_year_observed"]
    df = df.merge(first_year, on="cik", how="left")
    df["firm_age"] = df["fiscal_year"] - df["first_year_observed"]

    print(f"\nFirm age distribution:")
    print(f"  Median: {df['firm_age'].median():.0f} years")
    print(f"  Mean: {df['firm_age'].mean():.1f} years")
    print(f"  Max: {df['firm_age'].max():.0f} years")

    # Save back to panel
    df.to_parquet(BASE, index=False)
    print(f"Saved panel with firm_age: {len(df.columns)} columns")

    # --- Analysis on post-2008 data ---
    analysis = df[df["fiscal_year"] >= MIN_YEAR].copy()
    analysis = analysis.dropna(subset=["roa", "total_assets"])
    analysis = analysis[analysis["total_assets"] > 0]

    # 1. Age-volatility test (Jovanovic)
    print("\n=== Age-Volatility Test (Jovanovic) ===")
    sector_roa = analysis.groupby(["sector", "fiscal_year"])["roa"].median().reset_index()
    sector_roa.columns = ["sector", "fiscal_year", "sector_median_roa"]
    analysis = analysis.merge(sector_roa, on=["sector", "fiscal_year"], how="left")
    analysis["roa_abs_deviation"] = (analysis["roa"] - analysis["sector_median_roa"]).abs()
    analysis["log_assets"] = np.log(analysis["total_assets"].clip(lower=1))

    for col in ["roa_abs_deviation"]:
        lo, hi = analysis[col].quantile(0.01), analysis[col].quantile(0.99)
        analysis[col] = analysis[col].clip(lo, hi)

    reg_data = analysis.dropna(subset=["roa_abs_deviation", "firm_age", "log_assets"])
    X = sm.add_constant(reg_data[["firm_age", "log_assets"]])
    model = sm.OLS(reg_data["roa_abs_deviation"], X).fit(cov_type="HC1")
    print(f"  β(firm_age) = {model.params['firm_age']:.6f} (p={model.pvalues['firm_age']:.4f})")
    print(f"  β(log_assets) = {model.params['log_assets']:.6f}")
    print(f"  {'CONFIRMED' if model.params['firm_age'] < 0 and model.pvalues['firm_age'] < 0.05 else 'NOT CONFIRMED'}: older firms less volatile")

    # 2. Age-profitability profile
    print("\n=== Age-Profitability Profile ===")
    age_bins = [0, 3, 7, 15, 30, 999]
    age_labels = ["1-3yr", "4-7yr", "8-15yr", "16-30yr", "30+yr"]
    analysis["age_bin"] = pd.cut(analysis["firm_age"], bins=age_bins, labels=age_labels, right=True)

    age_profile = analysis.groupby("age_bin", observed=True).agg(
        n_firms=("cik", "nunique"),
        median_roa=("roa", "median"),
        mean_roa=("roa", "mean"),
        roa_std=("roa", "std"),
        median_assets=("total_assets", "median"),
    ).reset_index()
    age_profile.to_csv(DATA_DIR / "P03_age_profile.csv", index=False)

    for _, row in age_profile.iterrows():
        print(f"  {row['age_bin']}: {row['n_firms']:,} firms, median ROA={row['median_roa']:.4f}, σ={row['roa_std']:.4f}")

    # 3. Age and zombification
    print("\n=== Age × Zombie Cross-Tab ===")
    ie = analysis["interest_expense"].fillna(0)
    oi = analysis["operating_income"].fillna(0)
    analysis["is_zombie"] = (ie > 0) & (oi < ie)

    zombie_age = analysis.groupby("age_bin", observed=True).agg(
        zombie_pct=("is_zombie", "mean"),
        n_obs=("cik", "count"),
    ).reset_index()
    zombie_age.to_csv(DATA_DIR / "P03_zombie_age.csv", index=False)

    for _, row in zombie_age.iterrows():
        print(f"  {row['age_bin']}: {row['zombie_pct']*100:.1f}% zombie ({row['n_obs']:,} obs)")

    # 4. Cohort effects (recession scarring)
    print("\n=== Cohort Effects (Recession Scarring) ===")
    recession_entry_years = {2001, 2008, 2009, 2020}
    analysis["recession_cohort"] = analysis["first_year_observed"].isin(recession_entry_years)

    cohort_data = analysis.dropna(subset=["roa"])
    if cohort_data["recession_cohort"].sum() > 100:
        X = sm.add_constant(cohort_data[["recession_cohort", "firm_age", "log_assets"]])
        X["recession_cohort"] = X["recession_cohort"].astype(float)
        model = sm.OLS(cohort_data["roa"], X).fit(cov_type="HC1")
        print(f"  β(recession_cohort) = {model.params['recession_cohort']:.4f} (p={model.pvalues['recession_cohort']:.4f})")
        print(f"  {'SCARRING CONFIRMED' if model.params['recession_cohort'] < 0 and model.pvalues['recession_cohort'] < 0.05 else 'No significant scarring'}")

    # 5. Full results
    results = {
        "jovanovic_beta_age": round(model.params.get("firm_age", np.nan), 6) if "firm_age" in model.params else np.nan,
        "median_firm_age": df["firm_age"].median(),
        "zombie_youngest_pct": zombie_age.iloc[0]["zombie_pct"] if not zombie_age.empty else np.nan,
        "zombie_oldest_pct": zombie_age.iloc[-1]["zombie_pct"] if not zombie_age.empty else np.nan,
    }
    pd.DataFrame([results]).to_csv(DATA_DIR / "P03_firm_age.csv", index=False)
    print(f"\nSaved: P03_firm_age.csv, P03_age_profile.csv, P03_zombie_age.csv")


if __name__ == "__main__":
    run()
