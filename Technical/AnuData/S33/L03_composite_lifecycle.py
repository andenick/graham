#!/usr/bin/env python3
"""
S33 L03: Composite lifecycle stage = (Dickinson, RE/TE, firm_age) -> 7 tiers.

7-tier composite:
  startup        : Dickinson=introduction OR firm_age<3
  scale_up       : Dickinson=growth AND re_te in {growth, transition}
  established    : Dickinson=growth AND re_te=mature
  mature_payer   : Dickinson=mature AND re_te=mature
  mature_misc    : Dickinson=mature AND re_te!=mature
  decline        : Dickinson=decline
  zombie_walking : Dickinson=shake_out AND firm_age>=10 AND re_te=intro_or_distress
                   AND distressed (see below)

Distress condition (added 2026-12-19). Negative retained earnings alone also
catches firms that returned more cash through buybacks and dividends than they
retained (for example Apple from 2023), which are not in distress. A firm-year
counts as distressed when either holds:
  - interest coverage (operating_income / interest_expense) is below 1.5,
    with interest_expense > 0; or
  - operating cash flow was negative in at least 2 of the last 3 fiscal years
    (current year included).
A shake-out firm that fails this test falls to shake_out_other.

Output:
  data/lifecycle_composite.parquet
"""

from pathlib import Path
import pandas as pd
import os
DATA_ROOT = Path(os.environ.get("DATA_ROOT", "data"))

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
PANEL_PATH = DATA_ROOT / "graham_base.parquet"

dick = pd.read_parquet(DATA_DIR / "dickinson_stages.parquet")
rete = pd.read_parquet(DATA_DIR / "re_te_bins.parquet")
panel = pd.read_parquet(PANEL_PATH)[["cik", "fiscal_year", "sector",
                                     "operating_income", "interest_expense",
                                     "operating_cash_flow"]]

# Firm age = years since first appearance in panel
panel = panel.sort_values(["cik", "fiscal_year"])
panel["firm_age"] = panel.groupby("cik").cumcount()

# Distress flag (see docstring)
coverage = panel["operating_income"] / panel["interest_expense"].where(panel["interest_expense"] > 0)
low_coverage = coverage < 1.5
ocf_negative = (panel["operating_cash_flow"] < 0).astype(float).where(panel["operating_cash_flow"].notna())
ocf_neg_3y = ocf_negative.groupby(panel["cik"]).transform(lambda x: x.rolling(3, min_periods=2).sum())
panel["distressed"] = low_coverage | (ocf_neg_3y >= 2)
panel = panel.drop(columns=["operating_income", "interest_expense", "operating_cash_flow"])

m = dick.merge(rete, on=["cik", "fiscal_year"], how="left").merge(panel, on=["cik", "fiscal_year"], how="left")
m["distressed"] = m["distressed"].fillna(False).astype(bool)

def composite(row):
    d = row["stage_smoothed"]
    r = row["re_te_bin"]
    age = row["firm_age"]
    if pd.isna(age):
        return "unclassified"
    if d == "introduction" or age < 3:
        return "startup"
    if d == "growth" and r in {"growth", "transition"}:
        return "scale_up"
    if d == "growth" and r == "mature":
        return "established"
    if d == "mature" and r == "mature":
        return "mature_payer"
    if d == "mature":
        return "mature_misc"
    if d == "decline":
        return "decline"
    if d == "shake_out" and age >= 10 and r == "intro_or_distress" and row["distressed"]:
        return "zombie_walking"
    return "shake_out_other"

m["lifecycle_composite"] = m.apply(composite, axis=1)
m.to_parquet(DATA_DIR / "lifecycle_composite.parquet", index=False)

print(f"[L03] Wrote {len(m):,} rows")
print("\n[L03] Composite lifecycle distribution:")
for s, n in m["lifecycle_composite"].value_counts().items():
    print(f"  {s:20s}  {n:8,}  ({n/len(m)*100:.1f}%)")
