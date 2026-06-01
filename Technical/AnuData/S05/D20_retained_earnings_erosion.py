#!/usr/bin/env python3
"""D20: Retained Earnings Erosion — are firms eating through accumulated profits?"""
from pathlib import Path
import numpy as np, pandas as pd

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base.parquet"

def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    df = df.dropna(subset=["retained_earnings"])
    results = []
    for year, grp in df.groupby("fiscal_year"):
        if len(grp) < 50: continue
        neg_re = grp[grp["retained_earnings"] < 0]
        total_eq = grp["stockholders_equity"].sum() if grp["stockholders_equity"].notna().any() else 0
        results.append({"fiscal_year": year, "n_firms": len(grp),
                        "n_negative_re": len(neg_re),
                        "pct_negative_re": len(neg_re) / len(grp),
                        "total_negative_re_bn": neg_re["retained_earnings"].sum() / 1e9,
                        "negative_re_pct_equity": neg_re["retained_earnings"].sum() / total_eq if total_eq != 0 else np.nan})
    result = pd.DataFrame(results)
    # Track erosion events (flip from positive to negative)
    df_sorted = df.sort_values(["cik", "fiscal_year"])
    df_sorted["prev_re"] = df_sorted.groupby("cik")["retained_earnings"].shift(1)
    erosion = df_sorted[(df_sorted["prev_re"] > 0) & (df_sorted["retained_earnings"] < 0)]
    erosion_by_year = erosion.groupby("fiscal_year").size().reset_index(name="erosion_events")
    result = result.merge(erosion_by_year, on="fiscal_year", how="left")
    result["erosion_events"] = result["erosion_events"].fillna(0).astype(int)
    out = DATA_DIR / "D20_retained_earnings.csv"
    result.to_csv(out, index=False)
    print(f"Saved: {out} ({len(result)} years)")
    print(f"\n--- D20: Retained Earnings Erosion ---")
    for s, e in [(2005, 2009), (2010, 2019), (2020, 2025)]:
        dec = result[(result["fiscal_year"] >= s) & (result["fiscal_year"] <= e)]
        if not dec.empty:
            print(f"  {s}-{e}: % negative RE={dec['pct_negative_re'].mean():.1%}, "
                  f"Erosion events={dec['erosion_events'].mean():.0f}/yr")

if __name__ == "__main__": run()
