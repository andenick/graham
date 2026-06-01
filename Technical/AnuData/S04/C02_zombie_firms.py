#!/usr/bin/env python3
"""
C02: Zombie Firms

Firms that can't cover interest from operations (ICR < 1).
Tracks zombie share of firms, assets, and SGA (labor proxy) over time.
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base.parquet"


def analyze(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(subset=["operating_income", "interest_expense"])
    df = df[df["interest_expense"] > 0]
    df["icr"] = df["operating_income"] / df["interest_expense"]
    df["is_zombie"] = df["icr"] < 1

    results = []
    for year, grp in df.groupby("fiscal_year"):
        n = len(grp)
        zombies = grp[grp["is_zombie"]]
        row = {
            "fiscal_year": year,
            "n_firms_with_debt": n,
            "n_zombies": len(zombies),
            "zombie_share_firms": len(zombies) / n if n > 0 else 0,
        }

        if grp["total_assets"].notna().any():
            ta_all = grp["total_assets"].sum()
            ta_zombie = zombies["total_assets"].sum() if not zombies.empty else 0
            row["zombie_share_assets"] = ta_zombie / ta_all if ta_all > 0 else 0

        if "sga_expense" in grp.columns and grp["sga_expense"].notna().any():
            sga_all = grp["sga_expense"].sum()
            sga_zombie = zombies["sga_expense"].sum() if not zombies.empty else 0
            row["zombie_share_sga"] = sga_zombie / sga_all if sga_all > 0 else 0

        row["median_icr"] = grp["icr"].median()
        row["p10_icr"] = grp["icr"].quantile(0.10)

        results.append(row)

    return pd.DataFrame(results)


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    result = analyze(df)

    out = DATA_DIR / "C02_zombie_firms.csv"
    result.to_csv(out, index=False)
    print(f"Saved: {out} ({len(result)} years)")

    print(f"\n--- C02: Zombie Firms ---")
    for s, e in [(2005, 2007), (2008, 2009), (2010, 2019), (2020, 2025)]:
        dec = result[(result["fiscal_year"] >= s) & (result["fiscal_year"] <= e)]
        if not dec.empty:
            label = "GFC" if s == 2008 else f"{s}-{e}"
            print(f"  {label}: Zombie share={dec['zombie_share_firms'].mean():.1%}, "
                  f"Asset share={dec.get('zombie_share_assets', pd.Series()).mean():.1%}")


if __name__ == "__main__":
    run()
