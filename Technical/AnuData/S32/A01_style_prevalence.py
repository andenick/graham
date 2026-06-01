#!/usr/bin/env python3
"""
S32 A01: Style population over time.
Output:
  data/A01_style_prevalence.csv  (style x year x count, share)
  data/A01_style_prevalence_wide.csv  (year x styles)
"""

from pathlib import Path
import pandas as pd

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
df = pd.read_parquet(DATA_DIR / "firm_year_styles.parquet")

flag_cols = [c for c in df.columns if c.startswith("style_")]
records = []
for year, group in df.groupby("fiscal_year"):
    n = len(group)
    if n < 50:
        continue
    for col in flag_cols:
        cnt = int(group[col].fillna(0).sum())
        records.append({
            "fiscal_year": int(year),
            "style": col.replace("style_", ""),
            "count": cnt,
            "share": cnt / n,
            "n_universe": n,
        })

long = pd.DataFrame(records)
long.to_csv(DATA_DIR / "A01_style_prevalence.csv", index=False)

wide = long.pivot(index="fiscal_year", columns="style", values="share")
wide.to_csv(DATA_DIR / "A01_style_prevalence_wide.csv")

print(f"[A01] Wrote prevalence: {len(long)} rows long, {len(wide)} years wide")
print("\n[A01] Style share in 2024 (top 10):")
last = long[long.fiscal_year == long.fiscal_year.max()].sort_values("share", ascending=False)
for _, r in last.head(10).iterrows():
    print(f"  {r['style']:25s} {r['share']*100:5.2f}%   ({r['count']:,}/{r['n_universe']:,})")
