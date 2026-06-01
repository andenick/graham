#!/usr/bin/env python3
"""
S33 L02: DeAngelo-DeAngelo-Stulz (2006) RE/TE lifecycle bin.

Bin firm-year by retained_earnings / total_equity:
  re_te < 0      -> intro_or_distress
  0 <= re_te <0.2 -> growth
  0.2 <= re_te <0.6 -> transition
  re_te >= 0.6   -> mature

Output:
  data/re_te_bins.parquet
"""

from pathlib import Path
import numpy as np
import pandas as pd
import os
DATA_ROOT = Path(os.environ.get("DATA_ROOT", "data"))

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
PANEL_PATH = DATA_ROOT / "graham_base.parquet"

df = pd.read_parquet(PANEL_PATH)[["cik", "fiscal_year", "retained_earnings", "stockholders_equity"]]

with np.errstate(divide="ignore", invalid="ignore"):
    df["re_te"] = df["retained_earnings"] / df["stockholders_equity"].where(df["stockholders_equity"] > 0)

def bin_re_te(x):
    if pd.isna(x):
        return "unclassified"
    if x < 0:
        return "intro_or_distress"
    if x < 0.2:
        return "growth"
    if x < 0.6:
        return "transition"
    return "mature"

df["re_te_bin"] = df["re_te"].apply(bin_re_te)
out = df[["cik", "fiscal_year", "re_te", "re_te_bin"]]
out.to_parquet(DATA_DIR / "re_te_bins.parquet", index=False)

print(f"[L02] Wrote {len(out):,} rows")
print("\n[L02] RE/TE bin distribution:")
for b, n in out["re_te_bin"].value_counts().items():
    print(f"  {b:20s}  {n:8,}  ({n/len(out)*100:.1f}%)")
