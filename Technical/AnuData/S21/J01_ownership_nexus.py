#!/usr/bin/env python3
"""
J01: Ownership-Profitability Nexus — Azar/Schmalz common ownership test.

Tests whether concentrated institutional ownership predicts:
  higher markups, lower investment, more buybacks, fewer patents.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base_clean.parquet"
HOLDINGS_PATH = Path(__file__).parent.parent / "S07" / "data" / "institutional_holdings.parquet"
PATENTS_PATH = Path(__file__).parent.parent / "S07" / "data" / "patent_counts.parquet"
MIN_YEAR = 2015


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    df = df[df["fiscal_year"] >= MIN_YEAR].copy()
    df = df.dropna(subset=["total_assets", "revenue"])
    df = df[df["total_assets"] > 0]
    print(f"Loaded {len(df):,} records, {df['cik'].nunique():,} firms")

    # Merge ownership data
    if HOLDINGS_PATH.exists():
        holdings = pd.read_parquet(HOLDINGS_PATH)
        print(f"Holdings: {len(holdings):,} records")

        # Merge on cik + fiscal_year
        ownership_cols = [c for c in holdings.columns if c not in df.columns or c in ["cik", "fiscal_year"]]
        df = df.merge(
            holdings[ownership_cols], on=["cik", "fiscal_year"], how="left"
        )
    else:
        print("WARNING: No institutional holdings data. Computing sector-level proxies ...")
        # Compute inline
        for (sector, year), grp in df.groupby(["sector", "fiscal_year"]):
            shares = grp["shares_out_bs"].fillna(grp.get("shares_outstanding", pd.Series(dtype=float)))
            prices = grp.get("close_price", pd.Series(dtype=float))
            mkt_cap = (shares * prices).fillna(0)
            total_mkt = mkt_cap.sum()
            if total_mkt > 0:
                share_pct = mkt_cap / total_mkt
                hhi = (share_pct ** 2).sum()
                df.loc[grp.index, "hhi_market_cap"] = hhi

    # Merge patents
    if PATENTS_PATH.exists():
        patents = pd.read_parquet(PATENTS_PATH)
        if "cik" in patents.columns:
            pat_cols = ["cik", "n_patents"]
            if "n_citations" in patents.columns:
                pat_cols.append("n_citations")
            df = df.merge(patents[pat_cols].drop_duplicates("cik"), on="cik", how="left")
            df["n_patents"] = df["n_patents"].fillna(0)
            print(f"Patents merged: {(df['n_patents'] > 0).sum():,} firms with patents")

    # Compute dependent variables
    df["inv_rate"] = df["capital_expenditures"].fillna(0).abs() / df["total_assets"]
    df["buyback_rate"] = df["buyback_amount"].fillna(0).abs() / df["total_assets"]
    df["log_assets"] = np.log(df["total_assets"].clip(lower=1))
    df["cash_ratio"] = df["cash_and_equivalents"].fillna(0) / df["total_assets"]
    df["rd_intensity"] = df["rd_expense"].fillna(0) / df["revenue"].where(df["revenue"] > 0)

    # Ownership concentration variable
    ownership_var = None
    for candidate in ["common_ownership_proxy", "hhi_market_cap", "top5_mkt_share", "inst_ownership_proxy"]:
        if candidate in df.columns and df[candidate].notna().sum() > 1000:
            ownership_var = candidate
            break

    if ownership_var is None:
        print("ERROR: No ownership concentration variable available")
        return

    print(f"\nUsing ownership variable: {ownership_var}")

    # Winsorize
    for col in ["operating_margin", "inv_rate", "buyback_rate", "roa", "cash_ratio"]:
        if col in df.columns:
            lo, hi = df[col].dropna().quantile(0.01), df[col].dropna().quantile(0.99)
            df[col] = df[col].clip(lo, hi)

    # Sector + Year FE via dummies
    df["sector_code"] = pd.Categorical(df["sector"]).codes
    year_dummies = pd.get_dummies(df["fiscal_year"], prefix="yr", drop_first=True).astype(float)
    sector_dummies = pd.get_dummies(df["sector_code"], prefix="sec", drop_first=True).astype(float)

    results = []

    # --- Regression 1: Markups ---
    print("\n=== Reg 1: Operating Margin = f(ownership) ===")
    reg_data = df.dropna(subset=["operating_margin", ownership_var, "log_assets"]).copy()
    if len(reg_data) > 100:
        X = pd.concat([
            reg_data[[ownership_var, "log_assets"]].reset_index(drop=True),
            year_dummies.loc[reg_data.index].reset_index(drop=True),
        ], axis=1)
        X = sm.add_constant(X)
        y = reg_data["operating_margin"].reset_index(drop=True)
        model = sm.OLS(y, X).fit(cov_type="HC1")
        b = model.params[ownership_var]
        p = model.pvalues[ownership_var]
        print(f"  β({ownership_var}) = {b:.4f}, p = {p:.4f}")
        results.append({"dep_var": "operating_margin", "beta": round(b, 4), "se": round(model.bse[ownership_var], 4),
                         "pvalue": round(p, 4), "n_obs": int(model.nobs), "r2": round(model.rsquared, 4),
                         "hypothesis": "positive (market power)"})

    # --- Regression 2: Investment ---
    print("\n=== Reg 2: Investment Rate = f(ownership) ===")
    reg_data = df.dropna(subset=["inv_rate", ownership_var, "log_assets", "roa"]).copy()
    if len(reg_data) > 100:
        X = pd.concat([
            reg_data[[ownership_var, "log_assets", "roa"]].reset_index(drop=True),
            year_dummies.loc[reg_data.index].reset_index(drop=True),
        ], axis=1)
        X = sm.add_constant(X)
        y = reg_data["inv_rate"].reset_index(drop=True)
        model = sm.OLS(y, X).fit(cov_type="HC1")
        b = model.params[ownership_var]
        p = model.pvalues[ownership_var]
        print(f"  β({ownership_var}) = {b:.4f}, p = {p:.4f}")
        results.append({"dep_var": "inv_rate", "beta": round(b, 4), "se": round(model.bse[ownership_var], 4),
                         "pvalue": round(p, 4), "n_obs": int(model.nobs), "r2": round(model.rsquared, 4),
                         "hypothesis": "negative (underinvestment)"})

    # --- Regression 3: Buybacks ---
    print("\n=== Reg 3: Buyback Rate = f(ownership) ===")
    reg_data = df.dropna(subset=["buyback_rate", ownership_var, "log_assets", "cash_ratio"]).copy()
    if len(reg_data) > 100:
        X = pd.concat([
            reg_data[[ownership_var, "log_assets", "cash_ratio"]].reset_index(drop=True),
            year_dummies.loc[reg_data.index].reset_index(drop=True),
        ], axis=1)
        X = sm.add_constant(X)
        y = reg_data["buyback_rate"].reset_index(drop=True)
        model = sm.OLS(y, X).fit(cov_type="HC1")
        b = model.params[ownership_var]
        p = model.pvalues[ownership_var]
        print(f"  β({ownership_var}) = {b:.4f}, p = {p:.4f}")
        results.append({"dep_var": "buyback_rate", "beta": round(b, 4), "se": round(model.bse[ownership_var], 4),
                         "pvalue": round(p, 4), "n_obs": int(model.nobs), "r2": round(model.rsquared, 4),
                         "hypothesis": "positive (extraction)"})

    # --- Regression 4: Innovation ---
    if "n_patents" in df.columns and (df["n_patents"] > 0).sum() > 50:
        print("\n=== Reg 4: Patents = f(ownership) ===")
        df["log_patents"] = np.log(1 + df["n_patents"])
        reg_data = df.dropna(subset=["log_patents", ownership_var, "log_assets"]).copy()
        reg_data = reg_data[reg_data["log_patents"].notna()]
        if len(reg_data) > 50:
            controls = [ownership_var, "log_assets"]
            if "rd_intensity" in reg_data.columns:
                reg_data["rd_intensity"] = reg_data["rd_intensity"].fillna(0)
                controls.append("rd_intensity")
            X = sm.add_constant(reg_data[controls])
            y = reg_data["log_patents"]
            model = sm.OLS(y, X).fit(cov_type="HC1")
            b = model.params[ownership_var]
            p = model.pvalues[ownership_var]
            print(f"  β({ownership_var}) = {b:.4f}, p = {p:.4f}")
            results.append({"dep_var": "log_patents", "beta": round(b, 4), "se": round(model.bse[ownership_var], 4),
                             "pvalue": round(p, 4), "n_obs": int(model.nobs), "r2": round(model.rsquared, 4),
                             "hypothesis": "negative (innovation suppression)"})

    # Save results
    results_df = pd.DataFrame(results)
    results_df.to_csv(DATA_DIR / "J01_ownership_effects.csv", index=False)
    print(f"\nSaved: J01_ownership_effects.csv ({len(results_df)} regressions)")

    # Common ownership index by sector-year
    if ownership_var in df.columns:
        co_index = df.groupby(["sector", "fiscal_year"]).agg(
            mean_ownership=(ownership_var, "mean"),
            median_ownership=(ownership_var, "median"),
            n_firms=("cik", "nunique"),
        ).reset_index()
        co_index.to_csv(DATA_DIR / "J01_common_ownership.csv", index=False)
        print(f"Saved: J01_common_ownership.csv ({len(co_index)} sector-years)")

    # Summary
    print("\n=== Azar/Schmalz Hypothesis Summary ===")
    for _, row in results_df.iterrows():
        confirmed = (
            (row["hypothesis"].startswith("positive") and row["beta"] > 0 and row["pvalue"] < 0.05) or
            (row["hypothesis"].startswith("negative") and row["beta"] < 0 and row["pvalue"] < 0.05)
        )
        status = "CONFIRMED" if confirmed else "NOT CONFIRMED"
        print(f"  {row['dep_var']:20s}: β={row['beta']:+.4f} (p={row['pvalue']:.3f}) → {status}")


if __name__ == "__main__":
    run()
