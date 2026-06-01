#!/usr/bin/env python3
"""
S32 A05: Style transitions across firm lifetimes.

For each pair (style_A, style_B), compute P(firm carries B at t+5 | carried A at t).
Identifies graduation paths (growth -> compounder, growth -> mature) vs
degradation paths (growth -> zombie, defensive -> distressed).

Output:
  data/A05_style_transitions.csv
"""

from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
df = pd.read_parquet(DATA_DIR / "firm_year_styles.parquet")
flag_cols = [c for c in df.columns if c.startswith("style_")]

LAG = 5
df = df.sort_values(["cik", "fiscal_year"])

# Lookup of style flags at t+LAG
shifted = df.groupby("cik")[flag_cols].shift(-LAG)
shifted.columns = [c + "_t5" for c in shifted.columns]
combined = pd.concat([df[["cik", "fiscal_year"] + flag_cols], shifted], axis=1)

# Drop rows where t+5 is missing (firm exited)
combined = combined.dropna(subset=[c + "_t5" for c in flag_cols], how="all")

records = []
for a in flag_cols:
    base = combined[combined[a].fillna(0).astype(bool)]
    if len(base) < 50:
        continue
    n_base = len(base)
    for b in flag_cols:
        target = b + "_t5"
        # Some rows may have NaN in target if firm exited
        valid = base[base[target].notna()]
        n_valid = len(valid)
        if n_valid < 30:
            continue
        n_b = int(valid[target].astype(bool).sum())
        records.append({
            "from_style": a.replace("style_", ""),
            "to_style": b.replace("style_", ""),
            "n_from": n_base,
            "n_valid": n_valid,
            "n_to": n_b,
            "p_transition": n_b / n_valid,
            "exit_rate": 1 - (n_valid / n_base),
        })

trans = pd.DataFrame(records)
trans.to_csv(DATA_DIR / "A05_style_transitions.csv", index=False)

print(f"[A05] Wrote {len(trans)} (from,to) pairs at lag={LAG}")
print(f"\n[A05] Notable graduations (5yr later):")
notable = [
    ("growth", "compounder"),
    ("growth", "zombie"),
    ("growth", "asset_light"),
    ("hyper_growth", "growth"),
    ("hyper_growth", "compounder"),
    ("hyper_growth", "zombie"),
    ("compounder", "compounder"),
    ("cigar_butt", "distressed"),
    ("cigar_butt", "compounder"),
    ("magic_formula", "compounder"),
    ("classic_value", "compounder"),
    ("dividend_aristocrat", "zombie"),
    ("defensive", "distressed"),
]
for a, b in notable:
    row = trans[(trans.from_style == a) & (trans.to_style == b)]
    if len(row):
        r = row.iloc[0]
        print(f"  {a:22s} -> {b:22s}  P={r['p_transition']*100:5.2f}%  "
              f"(N={r['n_valid']:,}, exit={r['exit_rate']*100:.1f}%)")
