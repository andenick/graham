#!/usr/bin/env python3
"""
S33 L01: Dickinson (2011) cash-flow lifecycle stage.

Maps each firm-year to one of {introduction, growth, mature, shake_out, decline}
using the signs of operating, investing, financing cash flows.

Dickinson (2011, The Accounting Review) sign mapping:
  Stage         CFO   CFI   CFF
  Introduction   -    -     +
  Growth         +    -     +
  Mature         +    -     -
  Decline        -    +     +/-
  Shake-out      everything else (residual: 4 sign patterns)

We also produce a 3-year mode-smoothed stage to dampen one-year transactions noise.

Output:
  data/dickinson_stages.parquet  (cik, fiscal_year, stage_raw, stage_smoothed)
"""

from pathlib import Path
import numpy as np
import pandas as pd
import os
DATA_ROOT = Path(os.environ.get("DATA_ROOT", "data"))

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
PANEL_PATH = DATA_ROOT / "graham_base.parquet"

df = pd.read_parquet(PANEL_PATH)[["cik", "fiscal_year", "operating_cash_flow",
                                  "investing_cash_flow", "financing_cash_flow"]]
df = df.sort_values(["cik", "fiscal_year"]).reset_index(drop=True)

# Sign vectors
def sign_str(s):
    return np.where(s > 0, "+", np.where(s < 0, "-", "0"))

df["s_o"] = sign_str(df["operating_cash_flow"])
df["s_i"] = sign_str(df["investing_cash_flow"])
df["s_f"] = sign_str(df["financing_cash_flow"])

def classify(row):
    o, i, f = row["s_o"], row["s_i"], row["s_f"]
    if o == "0" or i == "0" or f == "0":
        return "unclassified"
    if o == "-" and i == "-" and f == "+":
        return "introduction"
    if o == "+" and i == "-" and f == "+":
        return "growth"
    if o == "+" and i == "-" and f == "-":
        return "mature"
    if o == "-" and i == "+":
        return "decline"
    return "shake_out"

df["stage_raw"] = df.apply(classify, axis=1)

# 3-year mode smoothing per firm
def smooth(group):
    s = group["stage_raw"]
    out = []
    for i in range(len(s)):
        window = s.iloc[max(0, i - 1): i + 2]
        out.append(window.mode().iloc[0] if len(window.mode()) else s.iloc[i])
    return out

print("[L01] Smoothing stages (3yr mode)...")
df["stage_smoothed"] = df.groupby("cik", sort=False, group_keys=False).apply(
    lambda g: pd.Series(smooth(g), index=g.index)
)

out = df[["cik", "fiscal_year", "stage_raw", "stage_smoothed"]]
out.to_parquet(DATA_DIR / "dickinson_stages.parquet", index=False)

print(f"[L01] Wrote {len(out):,} rows")
print("\n[L01] Stage distribution (smoothed):")
for stage, n in out["stage_smoothed"].value_counts().items():
    print(f"  {stage:18s}  {n:8,}  ({n/len(out)*100:.1f}%)")
