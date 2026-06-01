#!/usr/bin/env python3
"""
E04: Survival Analysis — Kaplan-Meier curves and Cox proportional hazards.

How long do firms survive? Does size, sector, or zombie status predict exit?
"""

from pathlib import Path

import pandas as pd
from lifelines import KaplanMeierFitter, CoxPHFitter

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base.parquet"
MIN_YEAR = 2008


def build_survival_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df[df["fiscal_year"] >= MIN_YEAR]

    firm_life = df.groupby("cik").agg(
        entry_year=("fiscal_year", "min"),
        exit_year=("fiscal_year", "max"),
        sector=("sector", "first"),
        median_revenue=("revenue", "median"),
        median_roa=("roa", "median"),
        median_leverage=("debt_to_equity", "median"),
        years_observed=("fiscal_year", "nunique"),
    ).reset_index()

    max_year = df["fiscal_year"].max()
    firm_life["duration"] = firm_life["exit_year"] - firm_life["entry_year"] + 1
    firm_life["event"] = (firm_life["exit_year"] < max_year - 1).astype(int)

    quartiles = firm_life["median_revenue"].quantile([0.25, 0.5, 0.75])
    firm_life["size_q"] = pd.cut(
        firm_life["median_revenue"],
        bins=[-float("inf"), quartiles[0.25], quartiles[0.5], quartiles[0.75], float("inf")],
        labels=["Q1_small", "Q2", "Q3", "Q4_large"],
    )

    return firm_life


def kaplan_meier(firm_life: pd.DataFrame) -> pd.DataFrame:
    results = []
    kmf = KaplanMeierFitter()

    for group_col in ["size_q", "sector"]:
        for group_val in firm_life[group_col].dropna().unique():
            subset = firm_life[firm_life[group_col] == group_val]
            if len(subset) < 30:
                continue
            kmf.fit(subset["duration"], event_observed=subset["event"], label=str(group_val))
            sf = kmf.survival_function_.reset_index()
            sf.columns = ["timeline", "survival"]
            sf["group_type"] = group_col
            sf["group_value"] = str(group_val)
            sf["n_firms"] = len(subset)
            sf["median_survival"] = kmf.median_survival_time_
            results.append(sf)

    return pd.concat(results, ignore_index=True) if results else pd.DataFrame()


def cox_regression(firm_life: pd.DataFrame) -> pd.DataFrame:
    cox_data = firm_life[["duration", "event", "median_revenue", "median_roa", "median_leverage"]].dropna()
    cox_data = cox_data[(cox_data["duration"] > 0) & (cox_data["median_revenue"] > 0)]
    cox_data["log_revenue"] = cox_data["median_revenue"].apply(lambda x: max(0, x)).apply(
        lambda x: pd.np.log(x) if x > 0 else 0
    ) if hasattr(pd, "np") else cox_data["median_revenue"].clip(lower=1).apply(lambda x: __import__("math").log(x))

    import numpy as np
    cox_data["log_revenue"] = np.log(cox_data["median_revenue"].clip(lower=1))

    for col in ["log_revenue", "median_roa", "median_leverage"]:
        lo, hi = cox_data[col].quantile(0.01), cox_data[col].quantile(0.99)
        cox_data[col] = cox_data[col].clip(lo, hi)

    cph = CoxPHFitter()
    cph.fit(cox_data[["duration", "event", "log_revenue", "median_roa", "median_leverage"]],
            duration_col="duration", event_col="event")

    summary = cph.summary.reset_index()
    summary.columns = ["variable"] + list(summary.columns[1:])
    return summary


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    print(f"Loaded {len(df):,} records")

    firm_life = build_survival_data(df)
    print(f"Firms: {len(firm_life):,}, Events (exits): {firm_life['event'].sum():,}")

    km = kaplan_meier(firm_life)
    p1 = DATA_DIR / "E04_survival_curves.csv"
    km.to_csv(p1, index=False)
    print(f"Saved: {p1} ({len(km):,} rows)")

    cox = cox_regression(firm_life)
    p2 = DATA_DIR / "E04_cox_results.csv"
    cox.to_csv(p2, index=False)
    print(f"Saved: {p2}")

    print(f"\n--- Cox PH Results ---")
    for _, row in cox.iterrows():
        print(f"  {row['variable']:20s}  HR={row['exp(coef)']:.3f}  p={row['p']:.4f}")

    print(f"\n--- Median Survival by Size ---")
    for sq in ["Q1_small", "Q2", "Q3", "Q4_large"]:
        subset = firm_life[firm_life["size_q"] == sq]
        if not subset.empty:
            kmf = KaplanMeierFitter()
            kmf.fit(subset["duration"], event_observed=subset["event"])
            print(f"  {sq:12s}: median={kmf.median_survival_time_:.1f} years, n={len(subset):,}")


if __name__ == "__main__":
    run()
