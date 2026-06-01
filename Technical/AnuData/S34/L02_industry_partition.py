#!/usr/bin/env python3
"""
S34 L02: Partition firms into industry groups for clustering.

Groups by sector (with renormalization). Where N >= 200, use sector. Where
N < 200, fall back to broader bucket. Outputs which group each firm belongs to.

Output:
  data/industry_groups.csv
"""

from pathlib import Path
import pandas as pd

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"

# Sector normalization (reuse from S32)
SECTOR_NORM = {
    "Information Technology": "Technology",
    "Health Care": "Healthcare",
    "Financials": "Financial Services",
}

df = pd.read_parquet(DATA_DIR / "trajectory_features.parquet")
df["sector_norm"] = df["sector"].replace(SECTOR_NORM)

counts = df["sector_norm"].value_counts()
print("[L02] Firm counts per normalized sector:")
print(counts)

# Group: use sector_norm if N >= 200, else "Other"
df["industry_group"] = df["sector_norm"].where(df["sector_norm"].map(counts) >= 200, "Other")

out = df[["cik", "sector", "sector_norm", "industry", "industry_group"]]
out.to_csv(DATA_DIR / "industry_groups.csv", index=False)

print(f"\n[L02] Wrote {len(out):,} firm-group rows")
print(f"\n[L02] Industry groups:")
for g, n in df["industry_group"].value_counts().items():
    print(f"  {g:25s}  {n:6,}")
