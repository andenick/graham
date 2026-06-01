#!/usr/bin/env python3
"""
S33 A01: Lifecycle stage distribution over time and by sector.

Output:
  data/A01_stage_by_year.csv
  data/A01_stage_by_sector.csv
"""

from pathlib import Path
import pandas as pd

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"

df = pd.read_parquet(DATA_DIR / "lifecycle_composite.parquet")

# By year
year = (df.groupby(["fiscal_year", "lifecycle_composite"]).size()
        .reset_index(name="count"))
year_totals = year.groupby("fiscal_year")["count"].transform("sum")
year["share"] = year["count"] / year_totals
year.to_csv(DATA_DIR / "A01_stage_by_year.csv", index=False)

# By sector
sec = (df.groupby(["sector", "lifecycle_composite"]).size()
       .reset_index(name="count"))
sec_totals = sec.groupby("sector")["count"].transform("sum")
sec["share"] = sec["count"] / sec_totals
sec.to_csv(DATA_DIR / "A01_stage_by_sector.csv", index=False)

print(f"[A01] Wrote {len(year)} year-stage and {len(sec)} sector-stage rows")
print("\n[A01] 2024 vs 1995 share (mature_payer):")
for stage in ["mature_payer", "decline", "scale_up", "zombie_walking"]:
    p1995 = year[(year.fiscal_year == 1995) & (year.lifecycle_composite == stage)]["share"].sum()
    p2024 = year[(year.fiscal_year == 2024) & (year.lifecycle_composite == stage)]["share"].sum()
    print(f"  {stage:18s}  1995: {p1995*100:5.1f}%  2024: {p2024*100:5.1f}%  delta: {(p2024-p1995)*100:+5.1f}pp")
