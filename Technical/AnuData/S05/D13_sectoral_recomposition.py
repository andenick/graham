#!/usr/bin/env python3
"""D13: Sectoral Recomposition — structural weight shifts in American capitalism."""
from pathlib import Path
import numpy as np, pandas as pd

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base.parquet"

def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    df = df[df["sector"] != "Unknown"]
    results = []
    for year, grp in df.groupby("fiscal_year"):
        total_ta = grp["total_assets"].sum() if grp["total_assets"].notna().any() else 0
        total_rev = grp["revenue"].sum() if grp["revenue"].notna().any() else 0
        total_ni = grp["net_income"].sum() if grp["net_income"].notna().any() else 0
        n_total = grp["cik"].nunique()
        for sector, sgrp in grp.groupby("sector"):
            row = {"fiscal_year": year, "sector": sector, "n_firms": sgrp["cik"].nunique()}
            row["firm_share"] = row["n_firms"] / n_total if n_total > 0 else 0
            if total_ta > 0 and sgrp["total_assets"].notna().any():
                row["asset_share"] = sgrp["total_assets"].sum() / total_ta
            if total_rev > 0 and sgrp["revenue"].notna().any():
                row["revenue_share"] = sgrp["revenue"].sum() / total_rev
            if total_ni != 0 and sgrp["net_income"].notna().any():
                row["profit_share"] = sgrp["net_income"].sum() / total_ni
            results.append(row)
    result = pd.DataFrame(results)
    out = DATA_DIR / "D13_sectoral_recomposition.csv"
    result.to_csv(out, index=False)
    print(f"Saved: {out} ({len(result):,} rows)")
    print(f"\n--- D13: Sectoral Recomposition ---")
    early = result[(result["fiscal_year"] >= 2005) & (result["fiscal_year"] < 2010)]
    late = result[result["fiscal_year"] >= 2020]
    if not early.empty and not late.empty:
        e_shares = early.groupby("sector")["asset_share"].mean()
        l_shares = late.groupby("sector")["asset_share"].mean()
        common = e_shares.index.intersection(l_shares.index)
        change = (l_shares.loc[common] - e_shares.loc[common]).sort_values(ascending=False)
        print("  Asset share change (2005-09 → 2020+):")
        for sector in change.head(5).index:
            print(f"    {sector:30s} {e_shares.loc[sector]:.1%} → {l_shares.loc[sector]:.1%} ({change.loc[sector]:+.1%})")

if __name__ == "__main__": run()
