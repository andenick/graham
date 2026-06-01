#!/usr/bin/env python3
"""
G02: Zombie Survival Paradox.

Do zombie firms (MEC < WACC or ICR < 1) actually die faster?
Or does cheap debt keep them alive?
"""

from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter, CoxPHFitter

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base.parquet"
MEC_FILE = Path(__file__).parent.parent / "S10" / "data" / "F06_mec_schedule.csv"
MIN_YEAR = 2008


def build_survival_data(df: pd.DataFrame, mec: pd.DataFrame) -> pd.DataFrame:
    df = df[df["fiscal_year"] >= MIN_YEAR].copy()

    # Zombie status (ICR < 1)
    df["is_zombie"] = (
        (df["operating_income"] < df["interest_expense"]) &
        df["interest_expense"].notna() & (df["interest_expense"] > 0)
    ).astype(int)

    # Firm-level aggregation
    firm = df.groupby("cik").agg(
        entry_year=("fiscal_year", "min"),
        exit_year=("fiscal_year", "max"),
        sector=("sector", "first"),
        median_revenue=("revenue", "median"),
        pct_zombie_years=("is_zombie", "mean"),
        median_fed_funds=("fed_funds_rate", "median"),
    ).reset_index()

    # Merge MEC data
    if not mec.empty:
        mec["cik"] = mec["cik"].astype(str)
        mec_firm = mec.groupby("cik").agg(
            median_aec=("aec", "median"),
            median_wacc=("wacc", "median"),
            pct_mec_above_wacc=("should_invest", "mean"),
        ).reset_index()
        firm = firm.merge(mec_firm, on="cik", how="left")

    max_year = df["fiscal_year"].max()
    firm["duration"] = firm["exit_year"] - firm["entry_year"] + 1
    firm["event"] = (firm["exit_year"] < max_year - 1).astype(int)
    firm["chronic_zombie"] = (firm["pct_zombie_years"] > 0.5).astype(int)
    firm["log_revenue"] = np.log(firm["median_revenue"].clip(lower=1))

    return firm


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    print(f"Loaded {len(df):,} records")

    mec = pd.read_csv(MEC_FILE, dtype={"cik": str}) if MEC_FILE.exists() else pd.DataFrame()

    firm = build_survival_data(df, mec)
    print(f"Firms: {len(firm):,}, Events: {firm['event'].sum():,}")
    print(f"Chronic zombies: {firm['chronic_zombie'].sum():,} ({firm['chronic_zombie'].mean():.1%})")

    # KM curves: zombie vs non-zombie
    kmf = KaplanMeierFitter()
    km_results = []

    for label, mask in [("Non-zombie", firm["chronic_zombie"] == 0),
                         ("Chronic zombie", firm["chronic_zombie"] == 1)]:
        sub = firm[mask]
        if len(sub) < 30:
            continue
        kmf.fit(sub["duration"], event_observed=sub["event"], label=label)
        sf = kmf.survival_function_.reset_index()
        sf.columns = ["timeline", "survival"]
        sf["group"] = label
        sf["n_firms"] = len(sub)
        sf["median_survival"] = kmf.median_survival_time_
        km_results.append(sf)
        print(f"  {label}: n={len(sub):,}, median survival={kmf.median_survival_time_:.1f} yr")

    # KM: MEC > WACC vs MEC < WACC
    if "pct_mec_above_wacc" in firm.columns:
        for label, mask in [("MEC > WACC (>50%)", firm["pct_mec_above_wacc"] > 0.5),
                             ("MEC < WACC (>50%)", firm["pct_mec_above_wacc"] <= 0.5)]:
            sub = firm[mask].dropna(subset=["pct_mec_above_wacc"])
            if len(sub) < 30:
                continue
            kmf.fit(sub["duration"], event_observed=sub["event"], label=label)
            sf = kmf.survival_function_.reset_index()
            sf.columns = ["timeline", "survival"]
            sf["group"] = label
            sf["n_firms"] = len(sub)
            sf["median_survival"] = kmf.median_survival_time_
            km_results.append(sf)
            print(f"  {label}: n={len(sub):,}, median survival={kmf.median_survival_time_:.1f} yr")

    if km_results:
        p1 = DATA_DIR / "G02_zombie_survival.csv"
        pd.concat(km_results).to_csv(p1, index=False)
        print(f"Saved: {p1}")

    # Cox PH
    cox_cols = ["duration", "event", "chronic_zombie", "log_revenue", "median_fed_funds"]
    if "median_aec" in firm.columns:
        cox_cols.append("median_aec")

    cox_data = firm[cox_cols].dropna()
    cox_data = cox_data[cox_data["duration"] > 0]

    for col in cox_cols[2:]:
        lo, hi = cox_data[col].quantile(0.01), cox_data[col].quantile(0.99)
        cox_data[col] = cox_data[col].clip(lo, hi)

    # Add interaction: zombie × fed_funds
    cox_data["zombie_x_rates"] = cox_data["chronic_zombie"] * cox_data["median_fed_funds"]

    cph = CoxPHFitter()
    cph.fit(cox_data, duration_col="duration", event_col="event")
    cox_summary = cph.summary.reset_index()

    p2 = DATA_DIR / "G02_zombie_cox.csv"
    cox_summary.to_csv(p2, index=False)
    print(f"Saved: {p2}")

    print(f"\n--- Cox PH: Zombie Survival ---")
    for _, row in cox_summary.iterrows():
        sig = "***" if row["p"] < 0.001 else ("**" if row["p"] < 0.01 else ("*" if row["p"] < 0.05 else ""))
        print(f"  {row['covariate']:25s}  HR={row['exp(coef)']:.3f}  p={row['p']:.4f} {sig}")

    # Capital misallocation
    if "median_aec" in firm.columns and "median_wacc" in firm.columns:
        misallocated = firm[firm["median_aec"] < firm["median_wacc"]]
        total_assets = df.groupby("cik")["total_assets"].last()
        trapped = total_assets.reindex(misallocated["cik"]).sum() / 1e12
        print(f"\n  Capital trapped in MEC < WACC firms: ${trapped:.1f}T")


if __name__ == "__main__":
    run()
