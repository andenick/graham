#!/usr/bin/env python3
"""
Q01: Earnings Quality — Beneish M-score + accrual quality.

Flags firms with potentially manipulated earnings using 8 financial ratios.
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base_clean.parquet"
MIN_YEAR = 2008
BENEISH_THRESHOLD = -1.78


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    df = df[df["fiscal_year"] >= MIN_YEAR].copy()
    df = df.dropna(subset=["total_assets"])
    df = df[df["total_assets"] > 0]
    df = df.sort_values(["cik", "fiscal_year"])
    print(f"Loaded {len(df):,} rows")

    # Lagged values
    for col in ["accounts_receivable", "gross_margin", "current_assets", "ppe_net",
                 "revenue", "depreciation_amortization", "sga_expense",
                 "total_liabilities", "total_assets"]:
        if col in df.columns:
            df[f"{col}_lag"] = df.groupby("cik")[col].shift(1)

    # --- Beneish 8 variables ---
    rev = df["revenue"].fillna(0)
    rev_lag = df["revenue_lag"].fillna(0)
    ta = df["total_assets"]

    # DSRI: Days Sales in Receivables Index
    ar_rev = df["accounts_receivable"].fillna(0) / rev.where(rev > 0)
    ar_rev_lag = df["accounts_receivable_lag"].fillna(0) / rev_lag.where(rev_lag > 0)
    df["dsri"] = ar_rev / ar_rev_lag.where(ar_rev_lag > 0)

    # GMI: Gross Margin Index
    gm = df["gross_margin"].fillna(0)
    gm_lag = df["gross_margin_lag"].fillna(0)
    df["gmi"] = gm_lag / gm.where(gm.abs() > 0.001)

    # AQI: Asset Quality Index
    ca = df["current_assets"].fillna(0)
    ppe = df["ppe_net"].fillna(0)
    aq = 1 - (ca + ppe) / ta
    ca_lag = df["current_assets_lag"].fillna(0)
    ppe_lag = df["ppe_net_lag"].fillna(0)
    ta_lag = df["total_assets_lag"].fillna(0)
    aq_lag = 1 - (ca_lag + ppe_lag) / ta_lag.where(ta_lag > 0)
    df["aqi"] = aq / aq_lag.where(aq_lag.abs() > 0.001)

    # SGI: Sales Growth Index
    df["sgi"] = rev / rev_lag.where(rev_lag > 0)

    # DEPI: Depreciation Index
    dep_rate = df["depreciation_amortization"].fillna(0) / (ppe + df["depreciation_amortization"].fillna(0)).where((ppe + df["depreciation_amortization"].fillna(0)) > 0)
    dep_rate_lag = df["depreciation_amortization_lag"].fillna(0) / (ppe_lag + df["depreciation_amortization_lag"].fillna(0)).where((ppe_lag + df["depreciation_amortization_lag"].fillna(0)) > 0)
    df["depi"] = dep_rate_lag / dep_rate.where(dep_rate > 0)

    # SGAI: SGA Index
    sga_rev = df["sga_expense"].fillna(0) / rev.where(rev > 0)
    sga_rev_lag = df["sga_expense_lag"].fillna(0) / rev_lag.where(rev_lag > 0)
    df["sgai"] = sga_rev / sga_rev_lag.where(sga_rev_lag > 0)

    # LVGI: Leverage Index
    lev = df["total_liabilities"].fillna(0) / ta
    lev_lag = df["total_liabilities_lag"].fillna(0) / ta_lag.where(ta_lag > 0)
    df["lvgi"] = lev / lev_lag.where(lev_lag > 0)

    # TATA: Total Accruals to Total Assets
    df["tata"] = (df["net_income"].fillna(0) - df["operating_cash_flow"].fillna(0)) / ta

    # --- M-Score ---
    df["m_score"] = (
        -4.84
        + 0.920 * df["dsri"].fillna(1)
        + 0.528 * df["gmi"].fillna(1)
        + 0.404 * df["aqi"].fillna(1)
        + 0.892 * df["sgi"].fillna(1)
        + 0.115 * df["depi"].fillna(1)
        - 0.172 * df["sgai"].fillna(1)
        + 4.679 * df["tata"].fillna(0)
        - 0.327 * df["lvgi"].fillna(1)
    )

    # Winsorize M-score
    lo, hi = df["m_score"].quantile(0.01), df["m_score"].quantile(0.99)
    df["m_score"] = df["m_score"].clip(lo, hi)

    df["manipulation_flag"] = df["m_score"] > BENEISH_THRESHOLD
    flagged = df["manipulation_flag"].sum()
    total = df["m_score"].notna().sum()
    print(f"\nM-Score computed: {total:,} firm-years")
    print(f"  Flagged (M > {BENEISH_THRESHOLD}): {flagged:,} ({flagged/total*100:.1f}%)")

    # Sector breakdown
    print("\nManipulation flag rate by sector:")
    sector_flags = df.groupby("sector").agg(
        n_obs=("m_score", "count"),
        flag_rate=("manipulation_flag", "mean"),
        median_mscore=("m_score", "median"),
    ).sort_values("flag_rate", ascending=False)

    for sector, row in sector_flags.iterrows():
        print(f"  {sector[:30]:30s}: {row['flag_rate']*100:5.1f}% flagged (median M={row['median_mscore']:.2f})")

    # Cross with ROA
    print("\nManipulation by ROA quartile:")
    df["roa_quartile"] = pd.qcut(df["roa"].dropna(), 4, labels=["Q1_low", "Q2", "Q3", "Q4_high"])
    roa_flags = df.groupby("roa_quartile", observed=True)["manipulation_flag"].mean()
    for q, rate in roa_flags.items():
        print(f"  {q}: {rate*100:.1f}% flagged")

    # --- Accrual Quality (Dechow-Dichev) ---
    print("\n=== Accrual Quality ===")
    df["wc_accruals"] = (
        (df["current_assets"].fillna(0) - df["cash_and_equivalents"].fillna(0))
        - (df["current_liabilities"].fillna(0))
    ) / ta
    df["ocf_scaled"] = df["operating_cash_flow"].fillna(0) / ta
    df["ocf_lag"] = df.groupby("cik")["ocf_scaled"].shift(1)
    df["ocf_lead"] = df.groupby("cik")["ocf_scaled"].shift(-1)

    aq_data = df.dropna(subset=["wc_accruals", "ocf_scaled", "ocf_lag", "ocf_lead"])
    if len(aq_data) > 1000:
        from statsmodels.api import OLS, add_constant
        X = add_constant(aq_data[["ocf_lag", "ocf_scaled", "ocf_lead"]])
        model = OLS(aq_data["wc_accruals"], X).fit()
        aq_data["accrual_residual"] = model.resid
        aq_std = aq_data.groupby("cik")["accrual_residual"].std().reset_index()
        aq_std.columns = ["cik", "accrual_quality"]
        print(f"  Accrual quality computed for {len(aq_std):,} firms")
        print(f"  Median accrual quality (σ): {aq_std['accrual_quality'].median():.4f}")
    else:
        aq_std = pd.DataFrame()
        print("  Insufficient data for Dechow-Dichev")

    # Save
    output_cols = ["cik", "fiscal_year", "m_score", "manipulation_flag", "dsri", "gmi", "aqi",
                   "sgi", "depi", "sgai", "lvgi", "tata", "sector"]
    result = df[output_cols].dropna(subset=["m_score"])
    result.to_csv(DATA_DIR / "Q01_earnings_quality.csv", index=False)
    print(f"\nSaved: Q01_earnings_quality.csv ({len(result):,} rows)")

    flags_summary = sector_flags.reset_index()
    flags_summary.to_csv(DATA_DIR / "Q01_mscore_flags.csv", index=False)
    print(f"Saved: Q01_mscore_flags.csv")


if __name__ == "__main__":
    run()
