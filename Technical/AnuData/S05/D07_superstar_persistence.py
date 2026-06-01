#!/usr/bin/env python3
"""D07: Superstar Persistence — do the same firms stay at the top?"""
from pathlib import Path
import numpy as np, pandas as pd

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base.parquet"

def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    df = df.dropna(subset=["revenue"])
    df = df[df["revenue"] > 0]
    top50_by_year = {}
    for year, grp in df.groupby("fiscal_year"):
        top = grp.nlargest(50, "revenue")
        top50_by_year[year] = set(top["cik"].values)
    years = sorted(top50_by_year.keys())
    results = []
    for i, yr in enumerate(years):
        row = {"fiscal_year": yr}
        if i >= 5:
            prev = top50_by_year[years[i - 5]]
            curr = top50_by_year[yr]
            row["overlap_5yr"] = len(curr & prev) / 50
        if i >= 1:
            prev = top50_by_year[years[i - 1]]
            curr = top50_by_year[yr]
            row["overlap_1yr"] = len(curr & prev) / 50
        results.append(row)
    result = pd.DataFrame(results)
    # Tenure analysis
    all_appearances = {}
    for yr, ciks in top50_by_year.items():
        for c in ciks:
            all_appearances.setdefault(c, []).append(yr)
    tenures = [len(yrs) for yrs in all_appearances.values()]
    result_meta = pd.DataFrame({"tenure_years": tenures})
    out = DATA_DIR / "D07_superstar_persistence.csv"
    result.to_csv(out, index=False)
    print(f"Saved: {out} ({len(result)} years)")
    print(f"\n--- D07: Superstar Persistence ---")
    if "overlap_5yr" in result.columns:
        print(f"  5-year overlap (avg): {result['overlap_5yr'].mean():.1%}")
    print(f"  1-year overlap (avg): {result['overlap_1yr'].mean():.1%}")
    print(f"  Median top-50 tenure: {np.median(tenures):.0f} years")
    print(f"  Permanent superstars (10+ yr): {sum(1 for t in tenures if t >= 10)}")
    print(f"  Transient (<3 yr): {sum(1 for t in tenures if t < 3)}")

if __name__ == "__main__": run()
