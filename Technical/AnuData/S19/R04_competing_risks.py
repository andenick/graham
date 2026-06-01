#!/usr/bin/env python3
"""
R04: Competing Risks Survival — separate acquisition, bankruptcy, and voluntary exit.

Tests whether zombies die differently from healthy firms and whether zombie
death is via bankruptcy or acquisition (bought out cheaply).
"""

from pathlib import Path

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base_clean.parquet"
EXIT_FILE = Path(__file__).parent.parent / "S12" / "data" / "H01_exit_classification.csv"
MIN_YEAR = 2008


def build_survival_dataset(df: pd.DataFrame, exits: pd.DataFrame) -> pd.DataFrame:
    """Construct survival dataset with entry/exit/type."""
    firm_stats = df.groupby("cik").agg(
        entry_year=("fiscal_year", "min"),
        last_year=("fiscal_year", "max"),
        mean_roa=("roa", "mean"),
        mean_assets=("total_assets", "mean"),
        mean_leverage=("debt_to_equity", "mean"),
    ).reset_index()

    max_year = df["fiscal_year"].max()

    # Zombie status: ever-zombie flag
    df_zombie = df.copy()
    ie = df_zombie["interest_expense"].fillna(0)
    oi = df_zombie["operating_income"].fillna(0)
    df_zombie["is_zombie"] = (ie > 0) & (oi < ie)
    zombie_pct = df_zombie.groupby("cik")["is_zombie"].mean().reset_index()
    zombie_pct.columns = ["cik", "zombie_pct"]
    firm_stats = firm_stats.merge(zombie_pct, on="cik", how="left")
    firm_stats["chronic_zombie"] = firm_stats["zombie_pct"] > 0.5

    # Sector (mode)
    sector_mode = df.groupby("cik")["sector"].agg(lambda x: x.mode().iloc[0] if len(x.mode()) > 0 else "Unknown")
    firm_stats = firm_stats.merge(sector_mode.rename("sector"), on="cik", how="left")

    # Duration
    firm_stats["duration"] = firm_stats["last_year"] - firm_stats["entry_year"] + 1

    # Exit type from H01
    if not exits.empty and "cik" in exits.columns:
        exit_map = exits.drop_duplicates("cik").set_index("cik")
        if "exit_type" in exit_map.columns:
            firm_stats = firm_stats.merge(
                exit_map[["exit_type"]], left_on="cik", right_index=True, how="left"
            )
        elif "status" in exit_map.columns:
            firm_stats = firm_stats.merge(
                exit_map[["status"]].rename(columns={"status": "exit_type"}),
                left_on="cik", right_index=True, how="left"
            )
        else:
            firm_stats["exit_type"] = "unknown"
    else:
        firm_stats["exit_type"] = "unknown"

    # Classify: active vs exited
    firm_stats["exited"] = firm_stats["last_year"] < max_year - 1
    firm_stats.loc[~firm_stats["exited"], "exit_type"] = "active"

    # Infer exit types if not from H01
    if firm_stats["exit_type"].isna().all() or (firm_stats["exit_type"] == "unknown").all():
        # Heuristic: classify exits using final-year characteristics
        final_year_data = df.groupby("cik").apply(
            lambda g: g.loc[g["fiscal_year"].idxmax()]
        )[["cik", "total_assets", "roa"]].reset_index(drop=True)
        firm_stats = firm_stats.merge(
            final_year_data.rename(columns={"total_assets": "final_assets", "roa": "final_roa"}),
            on="cik", how="left"
        )
        exited = firm_stats["exited"]
        if exited.sum() > 0:
            # Large + profitable at exit → likely acquired (big firms don't just vanish)
            sector_median = firm_stats.loc[exited, "final_assets"].median()
            likely_acquired = exited & (firm_stats["final_assets"] > sector_median) & (firm_stats["final_roa"].fillna(-1) > -0.05)
            # Small + unprofitable at exit → organic death
            likely_failed = exited & ~likely_acquired
            firm_stats.loc[likely_acquired, "exit_type"] = "acquired"
            firm_stats.loc[likely_failed, "exit_type"] = "organic_death"

    firm_stats["exit_type"] = firm_stats["exit_type"].fillna("active")

    return firm_stats


def cause_specific_cox(surv: pd.DataFrame, event_type: str, label: str) -> dict:
    """Run cause-specific Cox model for one event type."""
    data = surv[["duration", "exit_type", "mean_roa", "mean_assets",
                 "mean_leverage", "chronic_zombie", "sector"]].copy()
    data = data.dropna(subset=["duration", "mean_roa", "mean_assets"])
    data = data[data["duration"] > 0]

    # Event indicator: 1 if this event type, 0 otherwise (censored + other events)
    data["event"] = (data["exit_type"] == event_type).astype(int)

    # Covariates
    data["log_assets"] = np.log(data["mean_assets"].clip(lower=1))
    data["zombie_flag"] = data["chronic_zombie"].astype(int)

    # Winsorize
    for col in ["mean_roa", "mean_leverage"]:
        lo, hi = data[col].quantile(0.01), data[col].quantile(0.99)
        data[col] = data[col].clip(lo, hi)

    data["mean_leverage"] = data["mean_leverage"].fillna(0)

    # Sector dummies (top 5)
    top_sectors = data["sector"].value_counts().head(5).index
    for s in top_sectors:
        data[f"sector_{s[:8]}"] = (data["sector"] == s).astype(int)

    covariates = ["mean_roa", "log_assets", "mean_leverage", "zombie_flag"]
    covariates += [c for c in data.columns if c.startswith("sector_")]

    cph = CoxPHFitter()
    try:
        cph.fit(data[["duration", "event"] + covariates], duration_col="duration", event_col="event")

        return {
            "event_type": label,
            "n_events": int(data["event"].sum()),
            "n_total": len(data),
            "zombie_hr": round(np.exp(cph.params_["zombie_flag"]), 3),
            "zombie_pvalue": round(cph.summary.loc["zombie_flag", "p"], 4),
            "roa_hr": round(np.exp(cph.params_["mean_roa"]), 3),
            "roa_pvalue": round(cph.summary.loc["mean_roa", "p"], 4),
            "size_hr": round(np.exp(cph.params_["log_assets"]), 3),
            "size_pvalue": round(cph.summary.loc["log_assets", "p"], 4),
            "leverage_hr": round(np.exp(cph.params_["mean_leverage"]), 3),
            "concordance": round(cph.concordance_index_, 4),
        }
    except Exception as e:
        return {"event_type": label, "error": str(e)}


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    df = df[df["fiscal_year"] >= MIN_YEAR]
    print(f"Loaded {len(df):,} records, {df['cik'].nunique():,} firms")

    # Load exit classification
    exits = pd.DataFrame()
    if EXIT_FILE.exists():
        exits = pd.read_csv(EXIT_FILE, dtype=str)
        print(f"Exit classification: {len(exits):,} records")

    # Build survival dataset
    surv = build_survival_dataset(df, exits)
    print(f"\nSurvival dataset: {len(surv):,} firms")
    print(f"  Active: {(surv['exit_type'] == 'active').sum():,}")
    print(f"  Acquired: {(surv['exit_type'] == 'acquired').sum():,}")
    print(f"  Organic death: {(surv['exit_type'] == 'organic_death').sum():,}")
    print(f"  Chronic zombies: {surv['chronic_zombie'].sum():,}")

    results = []

    # All-cause Cox
    print("\n--- All-Cause Survival ---")
    all_cause = cause_specific_cox(surv, None, "all_exit")
    # Re-do with combined event
    surv_all = surv.copy()
    surv_all.loc[surv_all["exit_type"] != "active", "exit_type"] = "any_exit"
    all_result = cause_specific_cox(surv_all, "any_exit", "all_exit")
    if "error" not in all_result:
        print(f"  Zombie HR: {all_result['zombie_hr']} (p={all_result['zombie_pvalue']})")
    results.append(all_result)

    # Acquisition-specific
    print("\n--- Acquisition Risk ---")
    acq_result = cause_specific_cox(surv, "acquired", "acquisition")
    if "error" not in acq_result:
        print(f"  Zombie HR: {acq_result['zombie_hr']} (p={acq_result['zombie_pvalue']})")
        print(f"  N acquisitions: {acq_result['n_events']}")
    results.append(acq_result)

    # Bankruptcy/organic death
    print("\n--- Organic Death Risk ---")
    death_result = cause_specific_cox(surv, "organic_death", "organic_death")
    if "error" not in death_result:
        print(f"  Zombie HR: {death_result['zombie_hr']} (p={death_result['zombie_pvalue']})")
        print(f"  N deaths: {death_result['n_events']}")
    results.append(death_result)

    # Save results
    results_df = pd.DataFrame(results)
    results_df.to_csv(DATA_DIR / "R04_competing_risks.csv", index=False)
    print(f"\nSaved: {DATA_DIR / 'R04_competing_risks.csv'}")

    # Cumulative incidence by zombie status
    cif_data = []
    for zombie_status in [True, False]:
        sub = surv[surv["chronic_zombie"] == zombie_status]
        label = "zombie" if zombie_status else "healthy"
        for year in range(1, 20):
            survived = (sub["duration"] >= year).mean()
            acquired = ((sub["duration"] < year) & (sub["exit_type"] == "acquired")).mean()
            died = ((sub["duration"] < year) & (sub["exit_type"] == "organic_death")).mean()
            cif_data.append({
                "firm_age": year,
                "group": label,
                "survival_pct": round(survived * 100, 1),
                "cum_acquisition_pct": round(acquired * 100, 1),
                "cum_death_pct": round(died * 100, 1),
            })

    cif_df = pd.DataFrame(cif_data)
    cif_df.to_csv(DATA_DIR / "R04_cumulative_incidence.csv", index=False)
    print(f"Saved: {DATA_DIR / 'R04_cumulative_incidence.csv'}")

    # Summary
    print("\n=== Key Finding ===")
    if "error" not in acq_result and "error" not in death_result:
        print(f"  Zombie → acquisition HR: {acq_result['zombie_hr']}")
        print(f"  Zombie → death HR: {death_result['zombie_hr']}")
        if acq_result['zombie_hr'] > death_result['zombie_hr']:
            print("  → Zombies more likely to be ACQUIRED than to fail organically")
        else:
            print("  → Zombies more likely to FAIL than to be acquired")


if __name__ == "__main__":
    run()
