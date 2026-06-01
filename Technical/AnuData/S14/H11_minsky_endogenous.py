#!/usr/bin/env python3
"""
H11: Minsky with Endogenous Money — credit creation drives Ponzi classification.

Links FFIEC bank lending data to firm-level Minsky classification.
Tests whether credit expansion precedes financialization (post-Keynesian hypothesis).
"""

from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.stattools import grangercausalitytests
import os
DATA_ROOT = Path(os.environ.get("DATA_ROOT", "data"))

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base_clean.parquet"
FFIEC_PATH = Path(__file__).parent.parent / "S17" / "data" / "ffiec_full_panel.parquet"
FII_PATH = DATA_DIR / "H08_minsky_fii.csv"
H8_PATH = DATA_ROOT / "FED_H8_DATA/DATA/sector_snapshot.csv"
FRED_MACRO = Path(__file__).parent.parent / "S01" / "data" / "fred_macro.parquet"
MIN_YEAR = 2008


def classify_minsky(df: pd.DataFrame) -> pd.DataFrame:
    """Replicate H08 Minsky classification."""
    df = df.copy()
    ie = df["interest_expense"].fillna(0)
    oi = df["operating_income"].fillna(0)
    ocf = df["operating_cash_flow"].fillna(0)
    cl = df["current_liabilities"].fillna(0)

    df["minsky"] = "unknown"
    has_debt = ie > 0
    df.loc[has_debt & (oi >= ie) & (ocf >= ie + cl), "minsky"] = "hedge"
    df.loc[has_debt & (oi >= ie) & (ocf < ie + cl), "minsky"] = "speculative"
    df.loc[has_debt & (oi < ie), "minsky"] = "ponzi"
    return df


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    df = df[df["fiscal_year"] >= MIN_YEAR]
    print(f"Loaded {len(df):,} records")

    # Classify Minsky
    df = classify_minsky(df)
    classified = df[df["minsky"] != "unknown"]

    # Aggregate FII and Ponzi share by year
    fii_series = []
    for year, grp in classified.groupby("fiscal_year"):
        ta = grp["total_assets"].fillna(0)
        total_ta = ta.sum()
        if total_ta == 0:
            continue

        ponzi_assets = ta[grp["minsky"] == "ponzi"].sum()
        spec_assets = ta[grp["minsky"] == "speculative"].sum()
        hedge_assets = ta[grp["minsky"] == "hedge"].sum()

        fii = (ponzi_assets + 0.5 * spec_assets) / total_ta
        ponzi_share = (grp["minsky"] == "ponzi").mean()
        leverage = grp["total_liabilities"].fillna(0).sum() / grp["stockholders_equity"].fillna(1).clip(lower=1).sum()

        fii_series.append({
            "fiscal_year": year,
            "fii_flow": fii,
            "ponzi_share": ponzi_share,
            "ponzi_asset_share": ponzi_assets / total_ta,
            "hedge_share": (grp["minsky"] == "hedge").mean(),
            "leverage_agg": leverage,
            "n_firms": len(grp),
        })

    fii_df = pd.DataFrame(fii_series).sort_values("fiscal_year")
    print(f"FII series: {len(fii_df)} years")

    # --- Credit Data ---
    print("\n=== Loading Credit Data ===")

    # FFIEC bank lending
    credit_data = {}
    if FFIEC_PATH.exists():
        ffiec = pd.read_parquet(FFIEC_PATH)
        if "fiscal_year" in ffiec.columns and "loans_net" in ffiec.columns:
            bank_loans = ffiec.groupby("fiscal_year")["loans_net"].sum().reset_index()
            bank_loans.columns = ["fiscal_year", "total_bank_loans"]
            credit_data["bank_loans"] = bank_loans
            print(f"  FFIEC: {len(bank_loans)} years of bank lending data")

    # Fed H.8 aggregate
    if H8_PATH.exists():
        try:
            h8 = pd.read_csv(H8_PATH)
            print(f"  H.8: {len(h8)} records")
            # Parse if possible
            if "total_assets" in h8.columns or "ASSET" in h8.columns:
                credit_data["h8"] = h8
        except Exception as e:
            print(f"  H.8: Error loading - {e}")

    # --- Credit Impulse ---
    print("\n=== Credit Impulse ===")

    if "bank_loans" in credit_data:
        loans = credit_data["bank_loans"].sort_values("fiscal_year")
        loans["loan_growth"] = loans["total_bank_loans"].pct_change()
        loans["d_loan_growth"] = loans["loan_growth"].diff()

        # Merge with FII
        merged = fii_df.merge(loans, on="fiscal_year", how="inner")

        if len(merged) >= 5:
            # Credit impulse = change in loan growth
            merged["credit_impulse"] = merged["d_loan_growth"]

            merged.to_csv(DATA_DIR / "H11_credit_impulse.csv", index=False)
            print(f"Saved: H11_credit_impulse.csv ({len(merged)} years)")

            # Correlation
            corr = merged["credit_impulse"].corr(merged["ponzi_share"])
            print(f"  Credit impulse ↔ Ponzi share correlation: {corr:.3f}")

            # --- Granger Causality ---
            print("\n=== Granger Causality Tests ===")
            gc_data = merged[["ponzi_share", "loan_growth"]].dropna()
            if len(gc_data) >= 8:
                try:
                    # Credit → Ponzi?
                    print("  H₁: Bank credit growth → Ponzi share")
                    gc1 = grangercausalitytests(gc_data[["ponzi_share", "loan_growth"]], maxlag=2, verbose=False)
                    for lag, result in gc1.items():
                        f_stat = result[0]["ssr_ftest"][0]
                        p_val = result[0]["ssr_ftest"][1]
                        sig = "*" if p_val < 0.10 else ""
                        print(f"    Lag {lag}: F={f_stat:.2f}, p={p_val:.3f} {sig}")

                    # Ponzi → Credit?
                    print("  H₂: Ponzi share → Bank credit growth")
                    gc2 = grangercausalitytests(gc_data[["loan_growth", "ponzi_share"]], maxlag=2, verbose=False)
                    for lag, result in gc2.items():
                        f_stat = result[0]["ssr_ftest"][0]
                        p_val = result[0]["ssr_ftest"][1]
                        sig = "*" if p_val < 0.10 else ""
                        print(f"    Lag {lag}: F={f_stat:.2f}, p={p_val:.3f} {sig}")
                except Exception as e:
                    print(f"  Granger test error: {e}")
            else:
                print(f"  Insufficient data for Granger test ({len(gc_data)} obs)")

    # --- FII Decomposition ---
    print("\n=== FII Decomposition ===")

    # FII_stock: based on debt ratios and rollover risk
    stock_fii = []
    for year, grp in classified.groupby("fiscal_year"):
        ta = grp["total_assets"].fillna(0)
        total_ta = ta.sum()
        if total_ta == 0:
            continue

        # High leverage = high stock fragility
        de = grp["debt_to_equity"].fillna(0)
        high_lev = (de > de.quantile(0.75)) if len(de) > 10 else pd.Series(False, index=de.index)
        high_lev_asset_share = ta[high_lev].sum() / total_ta

        # Short-term debt pressure
        cl = grp["current_liabilities"].fillna(0)
        ca = grp["current_assets"].fillna(0)
        liquidity_stressed = (cl > ca)
        stressed_asset_share = ta[liquidity_stressed].sum() / total_ta

        stock_fii.append({
            "fiscal_year": year,
            "fii_stock": round(high_lev_asset_share * 0.5 + stressed_asset_share * 0.5, 4),
            "high_leverage_share": round(high_lev_asset_share, 4),
            "liquidity_stressed_share": round(stressed_asset_share, 4),
        })

    stock_df = pd.DataFrame(stock_fii)
    fii_df = fii_df.merge(stock_df, on="fiscal_year", how="left")

    # FII_credit: incorporating credit availability
    if "bank_loans" in credit_data:
        loans = credit_data["bank_loans"].copy()
        loans["loan_growth_norm"] = loans["total_bank_loans"].pct_change()
        # Tight credit = low loan growth → higher fragility
        loans["credit_tightness"] = 1 - loans["loan_growth_norm"].clip(-0.1, 0.2).rank(pct=True)
        fii_df = fii_df.merge(
            loans[["fiscal_year", "credit_tightness", "loan_growth_norm"]],
            on="fiscal_year", how="left"
        )
        fii_df["fii_credit"] = (
            0.5 * fii_df["fii_flow"]
            + 0.3 * fii_df["fii_stock"].fillna(0)
            + 0.2 * fii_df["credit_tightness"].fillna(0.5)
        )
    else:
        fii_df["fii_credit"] = fii_df["fii_flow"]

    # Save
    fii_df.to_csv(DATA_DIR / "H11_minsky_credit.csv", index=False)
    print(f"\nSaved: H11_minsky_credit.csv ({len(fii_df)} years)")

    print("\n=== FII Comparison ===")
    for _, row in fii_df.iterrows():
        yr = int(row["fiscal_year"])
        print(f"  {yr}: FII_flow={row['fii_flow']:.3f}, FII_stock={row.get('fii_stock', np.nan):.3f}, FII_credit={row.get('fii_credit', np.nan):.3f}")


if __name__ == "__main__":
    run()
