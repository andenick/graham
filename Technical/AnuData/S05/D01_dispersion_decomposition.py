#!/usr/bin/env python3
"""
D01: Profit Rate Dispersion Decomposition

Theil decomposition: is widening dispersion driven by between-sector
divergence or within-sector firm-level inequality?
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base.parquet"


def theil_decomposition(df: pd.DataFrame) -> pd.DataFrame:
    df = df[df["sector"] != "Unknown"].copy()
    df = df.dropna(subset=["operating_income", "total_assets"])
    df = df[df["total_assets"] > 0]
    df["r"] = df["operating_income"] / df["total_assets"]
    df = df[(df["r"] > -2) & (df["r"] < 2)]

    results = []
    for year, grp in df.groupby("fiscal_year"):
        if len(grp) < 100:
            continue

        r_bar = grp["operating_income"].sum() / grp["total_assets"].sum()
        total_var = grp["r"].var()

        between_var = 0
        within_var = 0
        total_assets_all = grp["total_assets"].sum()

        for sector, sgrp in grp.groupby("sector"):
            if len(sgrp) < 5:
                continue
            w_s = sgrp["total_assets"].sum() / total_assets_all
            r_s = sgrp["operating_income"].sum() / sgrp["total_assets"].sum()
            between_var += w_s * (r_s - r_bar) ** 2
            within_var += w_s * sgrp["r"].var()

        results.append({
            "fiscal_year": year,
            "n_firms": len(grp),
            "n_sectors": grp["sector"].nunique(),
            "general_rate": r_bar,
            "total_variance": total_var,
            "between_sector_var": between_var,
            "within_sector_var": within_var,
            "between_share": between_var / (between_var + within_var) if (between_var + within_var) > 0 else np.nan,
            "within_share": within_var / (between_var + within_var) if (between_var + within_var) > 0 else np.nan,
        })

    return pd.DataFrame(results)


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    result = theil_decomposition(df)

    out = DATA_DIR / "D01_dispersion_decomposition.csv"
    result.to_csv(out, index=False)
    print(f"Saved: {out} ({len(result)} years)")

    print(f"\n--- D01: Dispersion Decomposition ---")
    for s, e in [(2003, 2009), (2010, 2019), (2020, 2025)]:
        dec = result[(result["fiscal_year"] >= s) & (result["fiscal_year"] <= e)]
        if not dec.empty:
            print(f"  {s}-{e}: Between={dec['between_share'].mean():.1%}, "
                  f"Within={dec['within_share'].mean():.1%}, "
                  f"Total var={dec['total_variance'].mean():.4f}")

    print(f"\n  Key insight: {'WITHIN-sector' if result['within_share'].mean() > 0.5 else 'BETWEEN-sector'} "
          f"variance dominates ({result['within_share'].mean():.0%} of total)")


if __name__ == "__main__":
    run()
