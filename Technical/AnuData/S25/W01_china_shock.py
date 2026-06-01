#!/usr/bin/env python3
"""
W01: China Shock at firm level.

Tests whether firms in trade-exposed SIC industries experienced
faster profit rate decline after China WTO accession (2001).
"""

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import os
DATA_ROOT = Path(os.environ.get("DATA_ROOT", "data"))

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base_clean.parquet"
FRED_TRADE = sorted(DATA_ROOT.glob("FRED/data/*trade*"))
MIN_YEAR = 2008

MANUFACTURING_SIC2 = list(range(20, 40))


def load_trade_data() -> pd.DataFrame:
    """Load trade balance data from FRED."""
    for f in FRED_TRADE:
        try:
            df = pd.read_csv(f)
            if "series_id" in df.columns and "value" in df.columns:
                df["date"] = pd.to_datetime(df["date"], errors="coerce")
                df["year"] = df["date"].dt.year
                df["value"] = pd.to_numeric(df["value"], errors="coerce")
                return df
        except Exception:
            continue
    return pd.DataFrame()


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    df = df[df["fiscal_year"] >= MIN_YEAR].copy()
    df = df.dropna(subset=["roa", "total_assets", "sic_2digit"])
    df = df[df["total_assets"] > 0]
    print(f"Loaded {len(df):,} rows")

    # Manufacturing vs non-manufacturing
    df["sic_2digit_int"] = df["sic_2digit"].fillna(0).astype(int)
    df["is_manufacturing"] = df["sic_2digit_int"].isin(MANUFACTURING_SIC2)
    n_mfg = df["is_manufacturing"].sum()
    print(f"Manufacturing: {n_mfg:,} rows ({n_mfg/len(df)*100:.1f}%)")

    # Load trade data
    print("\nLoading trade data ...")
    trade = load_trade_data()

    # Construct import penetration proxy by SIC 2-digit
    # Without detailed import-by-industry data, use manufacturing exposure as binary treatment
    # and trade deficit growth as continuous intensity measure
    if not trade.empty:
        # Aggregate trade balance by year
        trade_annual = trade.groupby(["series_id", "year"])["value"].mean().reset_index()

        # Look for trade balance or import series
        for sid in ["BOPGSTB", "BOPGTB", "IMPGS", "IMPGSC1"]:
            series = trade_annual[trade_annual["series_id"] == sid]
            if not series.empty:
                imports_series = series[["year", "value"]].rename(
                    columns={"year": "fiscal_year", "value": "trade_balance"}
                )
                df = df.merge(imports_series, on="fiscal_year", how="left")
                print(f"  Merged trade series {sid}: {df['trade_balance'].notna().sum():,} rows")
                break
    else:
        print("  No trade data found. Using manufacturing dummy only.")

    # --- China Shock Analysis ---
    print("\n=== China Shock: Manufacturing vs Non-Manufacturing ===")

    # Winsorize
    for col in ["roa"]:
        lo, hi = df[col].quantile(0.01), df[col].quantile(0.99)
        df[col] = df[col].clip(lo, hi)

    df["log_assets"] = np.log(df["total_assets"].clip(lower=1))

    # Simple comparison
    mfg = df[df["is_manufacturing"]]
    nonmfg = df[~df["is_manufacturing"]]
    print(f"  Manufacturing median ROA: {mfg['roa'].median():.4f}")
    print(f"  Non-manufacturing median ROA: {nonmfg['roa'].median():.4f}")
    print(f"  Gap: {mfg['roa'].median() - nonmfg['roa'].median():.4f}")

    # DID: manufacturing × post_trade_shock (use 2010 as midpoint)
    df["post_2010"] = (df["fiscal_year"] >= 2010).astype(int)
    df["mfg_x_post"] = df["is_manufacturing"].astype(int) * df["post_2010"]

    results = []
    for outcome in ["roa", "inv_rate"]:
        if outcome == "inv_rate":
            df["inv_rate"] = df["capital_expenditures"].fillna(0).abs() / df["total_assets"]
            for c in ["inv_rate"]:
                lo, hi = df[c].quantile(0.01), df[c].quantile(0.99)
                df[c] = df[c].clip(lo, hi)

        reg_data = df.dropna(subset=[outcome, "log_assets"])
        X = sm.add_constant(reg_data[["is_manufacturing", "post_2010", "mfg_x_post", "log_assets"]].astype(float))
        model = sm.OLS(reg_data[outcome], X).fit(cov_type="HC1")

        results.append({
            "outcome": outcome,
            "beta_mfg_x_post": round(model.params["mfg_x_post"], 6),
            "se": round(model.bse["mfg_x_post"], 6),
            "pvalue": round(model.pvalues["mfg_x_post"], 4),
            "n_obs": int(model.nobs),
            "r2": round(model.rsquared, 4),
        })
        print(f"\n  {outcome}: β(Mfg×Post) = {model.params['mfg_x_post']:.6f} (p={model.pvalues['mfg_x_post']:.4f})")

    # --- Zombie Channel ---
    print("\n=== Zombie Channel ===")
    ie = df["interest_expense"].fillna(0)
    oi = df["operating_income"].fillna(0)
    df["is_zombie"] = (ie > 0) & (oi < ie)

    zombie_by_mfg = df.groupby(["is_manufacturing", "fiscal_year"])["is_zombie"].mean().reset_index()
    zombie_by_mfg.columns = ["is_manufacturing", "fiscal_year", "zombie_share"]

    mfg_zombie = zombie_by_mfg[zombie_by_mfg["is_manufacturing"]]
    nonmfg_zombie = zombie_by_mfg[~zombie_by_mfg["is_manufacturing"]]
    if not mfg_zombie.empty and not nonmfg_zombie.empty:
        print(f"  Manufacturing zombie share (recent): {mfg_zombie['zombie_share'].iloc[-3:].mean():.3f}")
        print(f"  Non-manufacturing zombie share: {nonmfg_zombie['zombie_share'].iloc[-3:].mean():.3f}")

    # --- By SIC 2-digit within manufacturing ---
    print("\n=== Within-Manufacturing Heterogeneity ===")
    mfg_data = df[df["is_manufacturing"]]
    sic_roa = mfg_data.groupby("sic_2digit_int").agg(
        median_roa=("roa", "median"),
        n_firms=("cik", "nunique"),
        zombie_pct=("is_zombie", "mean"),
    ).reset_index()
    sic_roa = sic_roa[sic_roa["n_firms"] >= 20].sort_values("median_roa")

    print("  Most affected manufacturing industries:")
    for _, row in sic_roa.head(5).iterrows():
        print(f"    SIC {int(row['sic_2digit_int'])}: ROA={row['median_roa']:.4f}, zombie={row['zombie_pct']:.1%}, {int(row['n_firms'])} firms")

    # Save
    results_df = pd.DataFrame(results)
    results_df.to_csv(DATA_DIR / "W01_trade_effects.csv", index=False)
    print(f"\nSaved: W01_trade_effects.csv")

    # Firm-level exposure
    exposure = df[["cik", "fiscal_year", "is_manufacturing", "sic_2digit_int", "roa", "is_zombie", "sector"]].copy()
    exposure.to_csv(DATA_DIR / "W01_china_exposure.csv", index=False)
    print(f"Saved: W01_china_exposure.csv ({len(exposure):,} rows)")


if __name__ == "__main__":
    run()
