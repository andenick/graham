#!/usr/bin/env python3
"""
X01: Proper DID for TCJA — with parallel trends testing and event study.

Treatment: firms with pre-TCJA ETR above median.
Outcomes: investment_rate, buyback_rate, operating_margin, roa.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base_clean.parquet"
MIN_YEAR = 2012
TREATMENT_YEAR = 2018


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    df = df[(df["fiscal_year"] >= MIN_YEAR) & (df["fiscal_year"] <= 2024)].copy()
    df = df.dropna(subset=["total_assets"])
    df = df[df["total_assets"] > 0]
    print(f"Loaded {len(df):,} rows")

    # Treatment: pre-TCJA ETR
    if "effective_tax_rate" in df.columns:
        etr_col = "effective_tax_rate"
    else:
        df["etr_computed"] = df["income_tax_expense"].fillna(0) / df["income_before_tax"].where(df["income_before_tax"] > 0)
        etr_col = "etr_computed"

    pre_tcja = df[(df["fiscal_year"] >= 2015) & (df["fiscal_year"] <= 2017)]
    firm_etr = pre_tcja.groupby("cik")[etr_col].mean().reset_index()
    firm_etr.columns = ["cik", "pre_etr"]
    firm_etr = firm_etr.dropna(subset=["pre_etr"])
    firm_etr = firm_etr[(firm_etr["pre_etr"] > 0) & (firm_etr["pre_etr"] < 0.6)]

    # Use quartile treatment (top vs bottom quartile, drop middle)
    q25 = firm_etr["pre_etr"].quantile(0.25)
    q75 = firm_etr["pre_etr"].quantile(0.75)
    firm_etr["treated"] = np.nan
    firm_etr.loc[firm_etr["pre_etr"] >= q75, "treated"] = 1
    firm_etr.loc[firm_etr["pre_etr"] <= q25, "treated"] = 0
    firm_etr = firm_etr.dropna(subset=["treated"])
    firm_etr["treated"] = firm_etr["treated"].astype(int)
    # Trim volatile ETR firms
    etr_vol = pre_tcja.groupby("cik")[etr_col].std().reset_index()
    etr_vol.columns = ["cik", "etr_vol"]
    firm_etr = firm_etr.merge(etr_vol, on="cik", how="left")
    firm_etr = firm_etr[firm_etr["etr_vol"].fillna(0) < 0.10]
    print(f"Treatment (quartile): {firm_etr['treated'].sum():,} high-ETR, {(1 - firm_etr['treated']).sum():,} low-ETR")
    print(f"  Q25={q25:.3f}, Q75={q75:.3f}")

    df = df.merge(firm_etr[["cik", "treated", "pre_etr"]], on="cik", how="inner")
    df["post"] = (df["fiscal_year"] >= TREATMENT_YEAR).astype(int)
    df["treat_x_post"] = df["treated"] * df["post"]
    df["log_assets"] = np.log(df["total_assets"].clip(lower=1))

    # Outcome variables
    df["inv_rate"] = df["capital_expenditures"].fillna(0).abs() / df["total_assets"]
    df["buyback_rate"] = df["buyback_amount"].fillna(0).abs() / df["total_assets"]

    for col in ["inv_rate", "buyback_rate", "roa", "operating_margin"]:
        if col in df.columns:
            lo, hi = df[col].dropna().quantile(0.01), df[col].dropna().quantile(0.99)
            df[col] = df[col].clip(lo, hi)

    outcomes = ["inv_rate", "buyback_rate", "operating_margin", "roa"]
    year_dummies = pd.get_dummies(df["fiscal_year"], prefix="yr", drop_first=True).astype(float)

    results = []
    parallel_trends = []

    for outcome in outcomes:
        data = df.dropna(subset=[outcome]).copy()
        if len(data) < 500:
            continue

        # --- Static DID ---
        X = sm.add_constant(data[["treated", "post", "treat_x_post", "log_assets"]])
        model = sm.OLS(data[outcome], X).fit(cov_type="cluster", cov_kwds={"groups": data["cik"]})

        results.append({
            "outcome": outcome,
            "method": "static_DID",
            "beta_treat_x_post": round(model.params["treat_x_post"], 6),
            "se": round(model.bse["treat_x_post"], 6),
            "pvalue": round(model.pvalues["treat_x_post"], 4),
            "n_obs": int(model.nobs),
            "r2": round(model.rsquared, 4),
        })

        print(f"\n{outcome}: β(Treat×Post) = {model.params['treat_x_post']:.6f} (p={model.pvalues['treat_x_post']:.4f})")

        # --- Event Study (Dynamic DID) ---
        event_years = sorted(data["fiscal_year"].unique())
        base_year = 2017  # last pre-treatment year

        for yr in event_years:
            if yr == base_year:
                parallel_trends.append({
                    "outcome": outcome, "year": yr, "beta": 0, "se": 0, "pvalue": 1,
                })
                continue

            data[f"treat_x_{yr}"] = (data["treated"] * (data["fiscal_year"] == yr)).astype(float)

        # All interaction terms
        interact_cols = [f"treat_x_{yr}" for yr in event_years if yr != base_year and f"treat_x_{yr}" in data.columns]
        if interact_cols:
            X_event = sm.add_constant(data[["treated", "log_assets"] + interact_cols])
            try:
                model_event = sm.OLS(data[outcome], X_event).fit(cov_type="HC1")
                for col in interact_cols:
                    yr = int(col.split("_")[-1])
                    parallel_trends.append({
                        "outcome": outcome,
                        "year": yr,
                        "beta": round(model_event.params.get(col, 0), 6),
                        "se": round(model_event.bse.get(col, 0), 6),
                        "pvalue": round(model_event.pvalues.get(col, 1), 4),
                    })
            except Exception:
                pass

        # Clean up temp columns
        for col in [c for c in data.columns if c.startswith("treat_x_2")]:
            data.drop(columns=[col], inplace=True, errors="ignore")

    # --- Parallel Trends Test ---
    print("\n=== Parallel Trends Test ===")
    pt_df = pd.DataFrame(parallel_trends)
    for outcome in outcomes:
        sub = pt_df[(pt_df["outcome"] == outcome) & (pt_df["year"] < TREATMENT_YEAR) & (pt_df["year"] != 2017)]
        if not sub.empty:
            any_sig = (sub["pvalue"] < 0.05).any()
            print(f"  {outcome}: {'FAILED' if any_sig else 'PASSED'} — {len(sub)} pre-treatment years, {(sub['pvalue'] < 0.05).sum()} significant")

    # Save
    results_df = pd.DataFrame(results)
    results_df.to_csv(DATA_DIR / "X01_did_results.csv", index=False)
    print(f"\nSaved: X01_did_results.csv ({len(results_df)} regressions)")

    pt_df.to_csv(DATA_DIR / "X01_parallel_trends.csv", index=False)
    print(f"Saved: X01_parallel_trends.csv ({len(pt_df)} event-study coefficients)")


if __name__ == "__main__":
    run()
