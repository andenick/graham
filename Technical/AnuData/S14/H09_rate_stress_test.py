#!/usr/bin/env python3
"""
H09: Interest Rate Stress Test.

Simulates: if fed funds rises to X%, how many firms become zombies?
Uses the empirical rate pass-through coefficient (β=0.21).
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base.parquet"
DEBT_FILE = Path(__file__).parent.parent / "S10" / "data" / "F03_firm_debt.csv"
PASS_THROUGH = 0.21  # from F05: when fed funds rises 1%, firm rates rise 0.21%
MIN_YEAR = 2020  # stress test on recent data only

SCENARIOS = [3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 10.0]


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    debt = pd.read_csv(DEBT_FILE, dtype={"cik": str})
    base = pd.read_parquet(BASE, columns=["cik", "fiscal_year", "sector", "operating_income",
                                           "total_assets", "fed_funds_rate"])
    base["cik"] = base["cik"].astype(str)

    # Use most recent year with good coverage
    latest = base[base["fiscal_year"] == base["fiscal_year"].max() - 1]
    debt_latest = debt[debt["fiscal_year"] == debt["fiscal_year"].max() - 1]

    merged = latest.merge(
        debt_latest[["cik", "fiscal_year", "total_debt", "implied_rd", "icr"]],
        on=["cik", "fiscal_year"], how="inner"
    )
    merged = merged.dropna(subset=["total_debt", "implied_rd", "operating_income"])
    merged = merged[merged["total_debt"] > 0]

    current_ff = merged["fed_funds_rate"].iloc[0] / 100
    print(f"Stress testing {len(merged):,} firms (FY {int(merged['fiscal_year'].iloc[0])})")
    print(f"Current fed funds: {current_ff:.2%}")
    print(f"Pass-through coefficient: {PASS_THROUGH}")

    results = []
    for scenario_ff in SCENARIOS:
        ff = scenario_ff / 100
        delta_ff = ff - current_ff
        delta_rd = PASS_THROUGH * delta_ff

        new_rd = merged["implied_rd"] + delta_rd
        new_ie = new_rd * merged["total_debt"]
        new_icr = merged["operating_income"] / new_ie.where(new_ie > 0)

        new_zombie = (new_icr < 1) | (merged["operating_income"] < 0)
        current_zombie = merged["icr"] < 1

        zombie_share = new_zombie.mean()
        new_zombies = (new_zombie & ~current_zombie).sum()
        assets_at_risk = merged.loc[new_zombie, "total_assets"].sum() / 1e12

        results.append({
            "scenario_fed_funds_pct": scenario_ff,
            "delta_ff_bps": int(delta_ff * 10000),
            "delta_rd_bps": int(delta_rd * 10000),
            "zombie_share": round(zombie_share, 4),
            "new_zombies": int(new_zombies),
            "total_zombies": int(new_zombie.sum()),
            "total_firms": len(merged),
            "assets_at_risk_tn": round(assets_at_risk, 2),
        })

        # Sector breakdown for this scenario
        for sector in merged["sector"].unique():
            mask = merged["sector"] == sector
            sz = new_zombie[mask].mean()
            if mask.sum() >= 10:
                results.append({
                    "scenario_fed_funds_pct": scenario_ff,
                    "sector": sector,
                    "zombie_share": round(sz, 4),
                    "total_firms": int(mask.sum()),
                    "assets_at_risk_tn": round(merged.loc[mask & new_zombie, "total_assets"].sum() / 1e12, 3),
                })

    out = pd.DataFrame(results)
    path = DATA_DIR / "H09_stress_test.csv"
    out.to_csv(path, index=False)
    print(f"Saved: {path} ({len(out):,} rows)")

    # Summary
    agg = [r for r in results if "sector" not in r or pd.isna(r.get("sector"))]
    print(f"\n--- Interest Rate Stress Test ---")
    print(f"  {'Scenario':>10s}  {'Δ(bps)':>8s}  {'Zombie%':>8s}  {'New Zombies':>12s}  {'Assets@Risk':>12s}")
    for r in agg:
        if "sector" not in r:
            print(f"  FF={r['scenario_fed_funds_pct']:.0f}%     {r['delta_ff_bps']:>+6d}bp   "
                  f"{r['zombie_share']:>7.1%}   {r['new_zombies']:>10,}   ${r['assets_at_risk_tn']:.1f}T")

    # Find the "zombie cliff"
    for r in agg:
        if "sector" not in r and r["zombie_share"] >= 0.6:
            print(f"\n  ZOMBIE CLIFF: At FF={r['scenario_fed_funds_pct']:.0f}%, "
                  f"zombie share hits {r['zombie_share']:.0%} (${r['assets_at_risk_tn']:.1f}T at risk)")
            break


if __name__ == "__main__":
    run()
