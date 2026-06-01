#!/usr/bin/env python3
"""
M03: Melitz-Polanec dynamic OP decomposition.

Decomposes aggregate ROA change into: within-firm, reallocation,
entry quality, exit selection. Answers whether secular stagnation
is firm-level or compositional.
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base_clean.parquet"
MIN_YEAR = 2008


def melitz_polanec(df1: pd.DataFrame, df2: pd.DataFrame, productivity_col: str = "roa",
                    share_col: str = "total_assets") -> dict:
    """Melitz-Polanec dynamic OP decomposition between two periods."""
    ciks_1 = set(df1["cik"].unique())
    ciks_2 = set(df2["cik"].unique())

    survivors = ciks_1 & ciks_2
    entrants = ciks_2 - ciks_1
    exiters = ciks_1 - ciks_2

    # Period averages for each group
    def weighted_stats(df, cik_set, label):
        sub = df[df["cik"].isin(cik_set)].copy()
        if sub.empty or sub[share_col].sum() == 0:
            return 0, 0, 0, 0
        ta = sub[share_col].fillna(0)
        total = ta.sum()
        shares = ta / total
        a = sub[productivity_col].fillna(0)
        mean_a = a.mean()
        weighted_a = (a * shares).sum()
        covariance = ((shares - shares.mean()) * (a - mean_a)).sum()
        return mean_a, weighted_a, covariance, total

    # Survivors in period 1
    s1_mean, s1_weighted, s1_cov, s1_total = weighted_stats(df1, survivors, "S1")
    # Survivors in period 2
    s2_mean, s2_weighted, s2_cov, s2_total = weighted_stats(df2, survivors, "S2")
    # Entrants
    e_mean, e_weighted, e_cov, e_total = weighted_stats(df2, entrants, "E")
    # Exiters
    x_mean, x_weighted, x_cov, x_total = weighted_stats(df1, exiters, "X")

    # Market shares of groups in their respective periods
    total_2 = df2[share_col].fillna(0).sum()
    total_1 = df1[share_col].fillna(0).sum()
    s_E = e_total / total_2 if total_2 > 0 else 0
    s_X = x_total / total_1 if total_1 > 0 else 0

    # Decomposition
    within = s2_mean - s1_mean
    reallocation = s2_cov - s1_cov
    entry_effect = s_E * (e_mean - s2_mean) if s_E > 0 else 0
    exit_effect = s_X * (s1_mean - x_mean) if s_X > 0 else 0
    total_change = within + reallocation + entry_effect + exit_effect

    return {
        "n_survivors": len(survivors),
        "n_entrants": len(entrants),
        "n_exiters": len(exiters),
        "within_firm": round(within, 6),
        "reallocation": round(reallocation, 6),
        "entry_effect": round(entry_effect, 6),
        "exit_effect": round(exit_effect, 6),
        "total_change": round(total_change, 6),
        "entrant_share": round(s_E, 4),
        "exiter_share": round(s_X, 4),
        "survivor_roa_1": round(s1_mean, 4),
        "survivor_roa_2": round(s2_mean, 4),
        "entrant_roa": round(e_mean, 4),
        "exiter_roa": round(x_mean, 4),
    }


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    df = df[df["fiscal_year"] >= MIN_YEAR].copy()
    df = df.dropna(subset=["roa", "total_assets"])
    df = df[df["total_assets"] > 0]
    # Winsorize
    lo, hi = df["roa"].quantile(0.01), df["roa"].quantile(0.99)
    df["roa"] = df["roa"].clip(lo, hi)
    print(f"Loaded {len(df):,} rows")

    # Define windows
    windows = [
        ("2008-2012", "2013-2017", 2008, 2012, 2013, 2017),
        ("2013-2017", "2018-2022", 2013, 2017, 2018, 2022),
        ("2008-2012", "2018-2022", 2008, 2012, 2018, 2022),
        ("2008-2012", "2020-2024", 2008, 2012, 2020, 2024),
    ]

    results = []
    for label1, label2, s1, e1, s2, e2 in windows:
        df1 = df[(df["fiscal_year"] >= s1) & (df["fiscal_year"] <= e1)]
        df2 = df[(df["fiscal_year"] >= s2) & (df["fiscal_year"] <= e2)]

        # Use firm averages within each window
        avg1 = df1.groupby("cik").agg(roa=("roa", "mean"), total_assets=("total_assets", "mean")).reset_index()
        avg2 = df2.groupby("cik").agg(roa=("roa", "mean"), total_assets=("total_assets", "mean")).reset_index()

        decomp = melitz_polanec(avg1, avg2)
        decomp["period_1"] = label1
        decomp["period_2"] = label2
        results.append(decomp)

        print(f"\n=== {label1} → {label2} ===")
        print(f"  Survivors: {decomp['n_survivors']:,}, Entrants: {decomp['n_entrants']:,}, Exiters: {decomp['n_exiters']:,}")
        print(f"  Within-firm:   {decomp['within_firm']:+.6f}")
        print(f"  Reallocation:  {decomp['reallocation']:+.6f}")
        print(f"  Entry effect:  {decomp['entry_effect']:+.6f} (entrant ROA: {decomp['entrant_roa']:.4f})")
        print(f"  Exit effect:   {decomp['exit_effect']:+.6f} (exiter ROA: {decomp['exiter_roa']:.4f})")
        print(f"  Total change:  {decomp['total_change']:+.6f}")

        # Dominant component
        components = {
            "within_firm": abs(decomp["within_firm"]),
            "reallocation": abs(decomp["reallocation"]),
            "entry_effect": abs(decomp["entry_effect"]),
            "exit_effect": abs(decomp["exit_effect"]),
        }
        dominant = max(components, key=components.get)
        print(f"  Dominant: {dominant}")

    results_df = pd.DataFrame(results)
    results_df.to_csv(DATA_DIR / "M03_decomposition.csv", index=False)
    print(f"\nSaved: M03_decomposition.csv")

    # --- Sector-Level Decomposition ---
    print("\n=== Sector-Level Decomposition (2008-2012 → 2018-2022) ===")
    sector_results = []
    df1_all = df[(df["fiscal_year"] >= 2008) & (df["fiscal_year"] <= 2012)]
    df2_all = df[(df["fiscal_year"] >= 2018) & (df["fiscal_year"] <= 2022)]

    for sector in sorted(df["sector"].dropna().unique()):
        s1 = df1_all[df1_all["sector"] == sector]
        s2 = df2_all[df2_all["sector"] == sector]
        if s1["cik"].nunique() < 20 or s2["cik"].nunique() < 20:
            continue

        avg1 = s1.groupby("cik").agg(roa=("roa", "mean"), total_assets=("total_assets", "mean")).reset_index()
        avg2 = s2.groupby("cik").agg(roa=("roa", "mean"), total_assets=("total_assets", "mean")).reset_index()
        decomp = melitz_polanec(avg1, avg2)
        decomp["sector"] = sector
        sector_results.append(decomp)

        dominant = max({k: abs(v) for k, v in decomp.items()
                       if k in ["within_firm", "reallocation", "entry_effect", "exit_effect"]},
                       key=lambda k: abs(decomp.get(k, 0)))
        print(f"  {sector[:30]:30s}: Δ={decomp['total_change']:+.4f}, dominant={dominant}")

    if sector_results:
        pd.DataFrame(sector_results).to_csv(DATA_DIR / "M03_components.csv", index=False)
        print(f"Saved: M03_components.csv")


if __name__ == "__main__":
    run()
