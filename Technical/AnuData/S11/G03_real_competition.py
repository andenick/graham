#!/usr/bin/env python3
"""
G03: Shaikh Real Competition — Capital Flows Toward Above-Cost Returns.

Tests: sectors with AEC > WACC should attract capital (rising assets),
sectors with AEC < WACC should shed capital.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base.parquet"
WACC_FILE = Path(__file__).parent.parent / "S10" / "data" / "F04_wacc.csv"
MIN_YEAR = 2008


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    df = df[(df["fiscal_year"] >= MIN_YEAR) & (df["sector"] != "Unknown")]
    print(f"Loaded {len(df):,} records")

    # Sector total assets and AEC
    sector_yr = df.groupby(["sector", "fiscal_year"]).agg(
        total_assets_bn=("total_assets", lambda x: x.sum() / 1e9),
        total_oi_bn=("operating_income", lambda x: x.sum() / 1e9),
        n_firms=("cik", "nunique"),
    ).reset_index()
    sector_yr["aec"] = sector_yr["total_oi_bn"] / sector_yr["total_assets_bn"].where(sector_yr["total_assets_bn"] > 0)

    # Merge WACC
    if WACC_FILE.exists():
        wacc = pd.read_csv(WACC_FILE)
        sector_yr = sector_yr.merge(
            wacc[["sector", "fiscal_year", "wacc_median"]],
            on=["sector", "fiscal_year"], how="left"
        )
        sector_yr["aec_wacc_gap"] = sector_yr["aec"] - sector_yr["wacc_median"]
    else:
        sector_yr["wacc_median"] = np.nan
        sector_yr["aec_wacc_gap"] = np.nan

    # Asset growth
    sector_yr = sector_yr.sort_values(["sector", "fiscal_year"])
    sector_yr["asset_growth"] = sector_yr.groupby("sector")["total_assets_bn"].pct_change()
    sector_yr["firm_growth"] = sector_yr.groupby("sector")["n_firms"].pct_change()

    # Lagged gap
    sector_yr["gap_lag"] = sector_yr.groupby("sector")["aec_wacc_gap"].shift(1)

    # Save
    p1 = DATA_DIR / "G03_real_competition.csv"
    sector_yr.to_csv(p1, index=False)
    print(f"Saved: {p1} ({len(sector_yr):,} rows)")

    # Capital flow regression: Δassets = α + β × gap_lag
    clean = sector_yr.dropna(subset=["asset_growth", "gap_lag"])
    clean = clean[clean["asset_growth"].between(-0.5, 1.0)]
    clean = clean[clean["gap_lag"].between(-0.3, 0.3)]

    if len(clean) > 20:
        y = clean["asset_growth"]
        X = sm.add_constant(clean["gap_lag"])
        model = sm.OLS(y, X).fit(cov_type="HC1")

        print(f"\n--- Capital Flow Regression ---")
        print(f"  Δ(sector assets) = α + β × (AEC - WACC)_lag")
        print(f"  β = {model.params['gap_lag']:.4f} (p={model.pvalues['gap_lag']:.4f})")
        print(f"  n = {int(model.nobs)}, R² = {model.rsquared:.3f}")
        if model.params["gap_lag"] > 0 and model.pvalues["gap_lag"] < 0.05:
            print(f"  CONFIRMED: Capital flows toward sectors with AEC > WACC")
        else:
            print(f"  NOT CONFIRMED at 5% level")

    # Firm entry/exit regression: Δfirms = α + β × gap_lag
    clean2 = sector_yr.dropna(subset=["firm_growth", "gap_lag"])
    clean2 = clean2[clean2["firm_growth"].between(-0.5, 1.0)]

    if len(clean2) > 20:
        y = clean2["firm_growth"]
        X = sm.add_constant(clean2["gap_lag"])
        model2 = sm.OLS(y, X).fit(cov_type="HC1")
        print(f"\n--- Entry/Exit Regression ---")
        print(f"  Δ(firms) = α + β × (AEC - WACC)_lag")
        print(f"  β = {model2.params['gap_lag']:.4f} (p={model2.pvalues['gap_lag']:.4f})")

    # Half-life of gap
    sector_yr["gap_abs"] = sector_yr["aec_wacc_gap"].abs()
    gap_trend = sector_yr.groupby("fiscal_year")["gap_abs"].median().reset_index()
    if len(gap_trend) > 5:
        gap_trend["log_gap"] = np.log(gap_trend["gap_abs"].clip(lower=0.001))
        X = sm.add_constant(gap_trend["fiscal_year"])
        m = sm.OLS(gap_trend["log_gap"], X).fit()
        decay_rate = m.params["fiscal_year"]
        if decay_rate < 0:
            half_life = -np.log(2) / decay_rate
            print(f"\n--- Equalization Speed ---")
            print(f"  Gap decay rate: {decay_rate:.4f}/year")
            print(f"  Half-life: {half_life:.1f} years")

    # Cross-section summary
    print(f"\n--- Sector AEC-WACC Gap and Capital Response (2020+) ---")
    recent = sector_yr[sector_yr["fiscal_year"] >= 2020]
    summary = recent.groupby("sector").agg(
        gap=("aec_wacc_gap", "median"),
        asset_g=("asset_growth", "median"),
        firm_g=("firm_growth", "median"),
    ).sort_values("gap", ascending=False)
    for sector, row in summary.iterrows():
        ag = f"{row['asset_g']:+.1%}" if pd.notna(row["asset_g"]) else "N/A"
        fg = f"{row['firm_g']:+.1%}" if pd.notna(row["firm_g"]) else "N/A"
        print(f"  {sector:30s}  Gap={row['gap']:+.3f}  ΔAssets={ag}  ΔFirms={fg}")


if __name__ == "__main__":
    run()
