#!/usr/bin/env python3
"""
D02: Zombie Firm Profiling

Who are the zombies? Size, sector, trajectory, recovery/exit rates.
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base.parquet"


def analyze(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = df.dropna(subset=["operating_income", "interest_expense"])
    df = df[df["interest_expense"] > 0]
    df["icr"] = df["operating_income"] / df["interest_expense"]
    df["is_zombie"] = df["icr"] < 1

    # Firm-level zombie history
    firm_years = df.pivot_table(index="cik", columns="fiscal_year", values="is_zombie", aggfunc="last")

    profiles = []
    for cik in firm_years.index:
        row = firm_years.loc[cik].dropna()
        if row.empty:
            continue
        zombie_years = row[row == True].index.tolist()
        total_years = len(row)

        max_streak = 0
        streak = 0
        for yr in sorted(row.index):
            if row[yr]:
                streak += 1
                max_streak = max(max_streak, streak)
            else:
                streak = 0

        firm_data = df[df["cik"] == cik].iloc[-1]
        profiles.append({
            "cik": cik,
            "company_name": firm_data.get("company_name", ""),
            "sector": firm_data.get("sector", "Unknown"),
            "total_years_in_panel": total_years,
            "zombie_years": len(zombie_years),
            "zombie_pct": len(zombie_years) / total_years,
            "max_zombie_streak": max_streak,
            "last_year_zombie": row.iloc[-1] if not row.empty else False,
            "latest_revenue": firm_data.get("revenue", np.nan),
            "latest_assets": firm_data.get("total_assets", np.nan),
        })

    profiles_df = pd.DataFrame(profiles)

    # Year-level dynamics
    dynamics = []
    years = sorted(df["fiscal_year"].unique())
    for i in range(1, len(years)):
        yr, prev_yr = years[i], years[i - 1]
        curr = df[df["fiscal_year"] == yr][["cik", "is_zombie"]].set_index("cik")
        prev = df[df["fiscal_year"] == prev_yr][["cik", "is_zombie"]].set_index("cik")
        common = curr.index.intersection(prev.index)
        if len(common) < 50:
            continue

        stayed_zombie = ((prev.loc[common, "is_zombie"]) & (curr.loc[common, "is_zombie"])).sum()
        recovered = ((prev.loc[common, "is_zombie"]) & (~curr.loc[common, "is_zombie"])).sum()
        became_zombie = ((~prev.loc[common, "is_zombie"]) & (curr.loc[common, "is_zombie"])).sum()
        prev_zombies = prev.loc[common, "is_zombie"].sum()

        dynamics.append({
            "fiscal_year": yr,
            "n_common": len(common),
            "stayed_zombie": stayed_zombie,
            "recovered": recovered,
            "became_zombie": became_zombie,
            "persistence_rate": stayed_zombie / prev_zombies if prev_zombies > 0 else np.nan,
            "recovery_rate": recovered / prev_zombies if prev_zombies > 0 else np.nan,
        })

    return profiles_df, pd.DataFrame(dynamics)


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    profiles, dynamics = analyze(df)

    p1 = DATA_DIR / "D02_zombie_profiles.csv"
    profiles.to_csv(p1, index=False)
    print(f"Saved: {p1} ({len(profiles):,} firms)")

    p2 = DATA_DIR / "D02_zombie_dynamics.csv"
    dynamics.to_csv(p2, index=False)
    print(f"Saved: {p2} ({len(dynamics)} years)")

    print(f"\n--- D02: Zombie Profiling ---")
    chronic = profiles[profiles["zombie_pct"] > 0.5]
    print(f"  Chronic zombies (>50% of years): {len(chronic):,} / {len(profiles):,} ({len(chronic)/len(profiles):.1%})")
    print(f"  Avg zombie streak: {profiles['max_zombie_streak'].mean():.1f} years")

    if not dynamics.empty:
        print(f"  Avg persistence rate: {dynamics['persistence_rate'].mean():.1%}")
        print(f"  Avg recovery rate: {dynamics['recovery_rate'].mean():.1%}")

    print(f"\n  Zombie concentration by sector:")
    sec = chronic.groupby("sector").size().sort_values(ascending=False).head(5)
    for sector, n in sec.items():
        print(f"    {sector:30s} {n:,}")


if __name__ == "__main__":
    run()
