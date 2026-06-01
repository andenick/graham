#!/usr/bin/env python3
"""D18: Asset-Light Transformation — revenue per unit of tangible capital."""
from pathlib import Path
import numpy as np, pandas as pd

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base.parquet"

def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    df = df.dropna(subset=["revenue", "total_assets"])
    df = df[(df["revenue"] > 0) & (df["total_assets"] > 0)]
    results = []
    for (sector, year), grp in df.groupby(["sector", "fiscal_year"]):
        if len(grp) < 5: continue
        rev = grp["revenue"].sum()
        ta = grp["total_assets"].sum()
        row = {"sector": sector, "fiscal_year": year, "n_firms": len(grp),
               "rev_to_assets": rev / ta}
        if "ppe_net" in grp.columns and grp["ppe_net"].notna().any():
            ppe = grp[grp["ppe_net"] > 0]["ppe_net"].sum()
            row["rev_to_ppe"] = rev / ppe if ppe > 0 else np.nan
            # Asset-light = firms with rev/ppe > 2x sector median
            firm_ratios = grp[grp["ppe_net"] > 0]["revenue"] / grp[grp["ppe_net"] > 0]["ppe_net"]
            if len(firm_ratios) > 10:
                threshold = firm_ratios.median() * 2
                row["pct_asset_light"] = (firm_ratios > threshold).mean()
        results.append(row)
    result = pd.DataFrame(results)
    out = DATA_DIR / "D18_asset_light.csv"
    result.to_csv(out, index=False)
    print(f"Saved: {out} ({len(result):,} rows)")
    print(f"\n--- D18: Asset-Light Transformation ---")
    agg = result.groupby("fiscal_year")["rev_to_assets"].mean()
    for s, e in [(2005, 2009), (2010, 2014), (2015, 2019), (2020, 2025)]:
        dec = agg.loc[s:e]
        if not dec.empty:
            print(f"  {s}-{e}: Rev/Assets={dec.mean():.2f}")

if __name__ == "__main__": run()
