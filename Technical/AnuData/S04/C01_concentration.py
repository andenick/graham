#!/usr/bin/env python3
"""
C01: Concentration Dynamics

Are industries getting more concentrated? CR4, CR8, HHI by sector over time.
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base.parquet"


def analyze(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(subset=["revenue"])
    df = df[df["revenue"] > 0]
    df = df[df["sector"] != "Unknown"]

    results = []
    for (sector, year), grp in df.groupby(["sector", "fiscal_year"]):
        n = len(grp)
        if n < 10:
            continue
        total_rev = grp["revenue"].sum()
        shares = (grp["revenue"] / total_rev).sort_values(ascending=False)

        results.append({
            "sector": sector,
            "fiscal_year": year,
            "n_firms": n,
            "total_revenue_bn": total_rev / 1e9,
            "cr4": shares.head(4).sum(),
            "cr8": shares.head(8).sum(),
            "hhi": (shares ** 2).sum(),
            "top1_share": shares.iloc[0],
            "gini": _gini(grp["revenue"].values),
        })

    return pd.DataFrame(results)


def _gini(x: np.ndarray) -> float:
    x = np.sort(x)
    n = len(x)
    if n < 2 or x.sum() == 0:
        return 0.0
    index = np.arange(1, n + 1)
    return (2 * (index * x).sum() / (n * x.sum())) - (n + 1) / n


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    result = analyze(df)

    out = DATA_DIR / "C01_concentration.csv"
    result.to_csv(out, index=False)
    print(f"Saved: {out} ({len(result):,} rows)")

    print(f"\n--- C01: Concentration Dynamics ---")
    # Trend by sector
    recent = result[result["fiscal_year"] >= 2020].groupby("sector")["cr4"].mean()
    early = result[(result["fiscal_year"] >= 2005) & (result["fiscal_year"] < 2010)].groupby("sector")["cr4"].mean()
    common = recent.index.intersection(early.index)
    if len(common) > 0:
        change = recent.loc[common] - early.loc[common]
        print("  CR4 change (2005-09 → 2020+):")
        for sector in change.sort_values(ascending=False).index[:8]:
            print(f"    {sector:30s} {early.loc[sector]:.3f} → {recent.loc[sector]:.3f} ({change.loc[sector]:+.3f})")


if __name__ == "__main__":
    run()
