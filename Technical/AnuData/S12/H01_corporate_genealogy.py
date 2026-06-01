#!/usr/bin/env python3
"""
H01: Corporate Genealogy — M&A vs Organic Exit.

Classifies firm exits using a size-based heuristic: large firms that
disappear were likely acquired, small firms likely died. Re-runs survival
analysis with the reclassification.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base.parquet"
MIN_YEAR = 2008
LARGE_FIRM_THRESHOLD_REVENUE = 1e9


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    df = df[df["fiscal_year"] >= MIN_YEAR]
    print(f"Loaded {len(df):,} records")

    max_year = df["fiscal_year"].max()

    firm = df.groupby("cik").agg(
        entry_year=("fiscal_year", "min"),
        exit_year=("fiscal_year", "max"),
        sector=("sector", "first"),
        last_revenue=("revenue", "last"),
        last_assets=("total_assets", "last"),
        max_revenue=("revenue", "max"),
    ).reset_index()

    firm["duration"] = firm["exit_year"] - firm["entry_year"] + 1
    firm["exited"] = firm["exit_year"] < max_year - 1

    # Classify exits
    firm["exit_type"] = "active"
    firm.loc[firm["exited"], "exit_type"] = "organic_death"
    firm.loc[
        firm["exited"] & (firm["last_revenue"].fillna(0) > LARGE_FIRM_THRESHOLD_REVENUE),
        "exit_type"
    ] = "likely_acquired"
    firm.loc[
        firm["exited"] & (firm["max_revenue"].fillna(0) > LARGE_FIRM_THRESHOLD_REVENUE * 5),
        "exit_type"
    ] = "likely_acquired"

    # Event coding
    firm["event_death"] = (firm["exit_type"] == "organic_death").astype(int)
    firm["event_any"] = firm["exited"].astype(int)

    # Save classification
    p1 = DATA_DIR / "H01_exit_classification.csv"
    firm[["cik", "entry_year", "exit_year", "duration", "exit_type", "sector",
          "last_revenue", "last_assets"]].to_csv(p1, index=False)
    print(f"Saved: {p1} ({len(firm):,} firms)")

    n_active = (firm["exit_type"] == "active").sum()
    n_death = (firm["exit_type"] == "organic_death").sum()
    n_acquired = (firm["exit_type"] == "likely_acquired").sum()
    print(f"  Active: {n_active:,} ({n_active/len(firm):.0%})")
    print(f"  Organic death: {n_death:,} ({n_death/len(firm):.0%})")
    print(f"  Likely acquired: {n_acquired:,} ({n_acquired/len(firm):.0%})")

    # Re-run survival with reclassification
    km_results = []
    kmf = KaplanMeierFitter()

    # Original: all exits as events
    valid = firm[firm["duration"] > 0]
    kmf.fit(valid["duration"], event_observed=valid["event_any"], label="All exits (original)")
    sf = kmf.survival_function_.reset_index()
    sf.columns = ["timeline", "survival"]
    sf["group"] = "All exits (original)"
    sf["median"] = kmf.median_survival_time_
    km_results.append(sf)
    print(f"\n  Original (all exits): median survival = {kmf.median_survival_time_:.1f} yr")

    # Reclassified: only organic deaths as events
    kmf.fit(valid["duration"], event_observed=valid["event_death"], label="Organic death only")
    sf = kmf.survival_function_.reset_index()
    sf.columns = ["timeline", "survival"]
    sf["group"] = "Organic death only"
    sf["median"] = kmf.median_survival_time_
    km_results.append(sf)
    print(f"  Reclassified (organic only): median survival = {kmf.median_survival_time_:.1f} yr")

    # By exit type
    for etype in ["organic_death", "likely_acquired"]:
        sub = valid[valid["exit_type"] == etype]
        if len(sub) < 30:
            continue
        print(f"  {etype}: n={len(sub):,}, median duration = {sub['duration'].median():.1f} yr, "
              f"median revenue = ${sub['last_revenue'].median():,.0f}" if sub['last_revenue'].notna().any() else "")

    p2 = DATA_DIR / "H01_survival_reclassified.csv"
    pd.concat(km_results).to_csv(p2, index=False)
    print(f"Saved: {p2}")

    # Sector breakdown
    print(f"\n--- Exit Type by Sector ---")
    for sector in firm["sector"].unique():
        sub = firm[(firm["sector"] == sector) & firm["exited"]]
        if len(sub) < 10:
            continue
        acq_pct = (sub["exit_type"] == "likely_acquired").mean()
        if acq_pct > 0.05:
            print(f"  {sector:30s}  Exits={len(sub):,}  Acquired={acq_pct:.0%}")


if __name__ == "__main__":
    run()
