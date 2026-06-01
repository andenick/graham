#!/usr/bin/env python3
"""
S34 L01: Trajectory feature extraction per firm.

For each firm with >=8 years of data, compute a 30-feature trajectory vector
summarizing the *path* (mean, slope, vol) of 10 financial metrics. This is the
input to clustering in M01.

Metrics (10):
  capex_to_sales, rd_to_sales, revenue_growth_yoy, gross_margin, operating_margin,
  roa, debt_to_assets, payout_to_ni, goodwill_growth_yoy, fcf_margin

For each metric: mean, slope (OLS time trend), and CV (vol/mean) -> 30 features.

Output:
  data/trajectory_features.parquet  (cik x 30 features + sector + industry)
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

MIN_YEARS = 8

print("[L01] Loading panel...")
df = pd.read_parquet(PANEL_PATH)
df = df.sort_values(["cik", "fiscal_year"]).reset_index(drop=True)

# Build per-year metrics
g = df.groupby("cik", sort=False)
df["capex_to_sales"] = df["capital_expenditures"].abs() / df["revenue"].where(df["revenue"] > 0)
df["rd_to_sales"] = df["rd_expense"].fillna(0) / df["revenue"].where(df["revenue"] > 0)
df["revenue_growth_yoy"] = (df["revenue"] / g["revenue"].shift(1)) - 1
df["debt_to_assets"] = df["long_term_debt"].fillna(0) / df["total_assets"].where(df["total_assets"] > 0)
shares = df["shares_outstanding"]
divs = df["dividends_per_share"] * shares
df["payout_to_ni"] = divs / df["net_income"].where(df["net_income"] > 0)
df["goodwill_growth_yoy"] = (df["goodwill"] / g["goodwill"].shift(1)) - 1
df["fcf_margin"] = df["free_cash_flow"] / df["revenue"].where(df["revenue"] > 0)

METRICS = ["capex_to_sales", "rd_to_sales", "revenue_growth_yoy", "gross_margin",
           "operating_margin", "roa", "debt_to_assets", "payout_to_ni",
           "goodwill_growth_yoy", "fcf_margin"]

# Clip extreme outliers
for m in METRICS:
    q01, q99 = df[m].quantile([0.01, 0.99])
    df[m] = df[m].clip(q01, q99)

print("[L01] Computing trajectory features...")

def slope_ols(y, x):
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    mask = ~(np.isnan(y) | np.isnan(x))
    if mask.sum() < 4:
        return np.nan
    y, x = y[mask], x[mask]
    if x.std() == 0:
        return np.nan
    return np.polyfit(x, y, 1)[0]

records = []
for cik, group in df.groupby("cik", sort=False):
    if len(group) < MIN_YEARS:
        continue
    rec = {"cik": cik,
           "sector": group["sector"].iloc[-1],
           "industry": group["industry"].iloc[-1],
           "n_years": len(group),
           "first_year": int(group["fiscal_year"].min()),
           "last_year": int(group["fiscal_year"].max())}
    years = group["fiscal_year"].values
    for m in METRICS:
        v = group[m]
        rec[f"{m}_mean"] = v.mean()
        rec[f"{m}_slope"] = slope_ols(v.values, years)
        std = v.std()
        mean_abs = abs(v.mean())
        rec[f"{m}_cv"] = std / mean_abs if mean_abs > 1e-6 else np.nan
    records.append(rec)

out = pd.DataFrame(records)
out.to_parquet(DATA_DIR / "trajectory_features.parquet", index=False)
print(f"[L01] Wrote {len(out):,} firms with trajectory features")
print(f"[L01] Feature cols: {len([c for c in out.columns if any(c.endswith(s) for s in ['_mean', '_slope', '_cv'])])}")
print(f"\n[L01] Sector distribution:")
for s, n in out["sector"].value_counts().items():
    print(f"  {s:25s}  {n:6,}")
