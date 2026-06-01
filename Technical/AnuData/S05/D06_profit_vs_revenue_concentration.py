#!/usr/bin/env python3
"""D06: Profit Concentration vs Revenue Concentration — is profit more concentrated?"""
from pathlib import Path
import numpy as np, pandas as pd

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base.parquet"

def _gini(x):
    x = np.sort(x[np.isfinite(x) & (x > 0)])
    n = len(x)
    if n < 2: return np.nan
    idx = np.arange(1, n + 1)
    return (2 * (idx * x).sum() / (n * x.sum())) - (n + 1) / n

def _top_share(x, pct):
    x = np.sort(x[np.isfinite(x) & (x > 0)])
    n = len(x)
    k = max(1, int(n * pct / 100))
    return x[-k:].sum() / x.sum() if x.sum() > 0 else np.nan

def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    results = []
    for year, grp in df.groupby("fiscal_year"):
        for metric in ["revenue", "operating_income", "net_income", "total_assets"]:
            vals = grp[metric].dropna().values
            if len(vals) < 100: continue
            results.append({"fiscal_year": year, "metric": metric, "n": len(vals),
                            "gini": _gini(vals), "top1": _top_share(vals, 1),
                            "top5": _top_share(vals, 5), "top10": _top_share(vals, 10)})
    result = pd.DataFrame(results)
    out = DATA_DIR / "D06_concentration_comparison.csv"
    result.to_csv(out, index=False)
    print(f"Saved: {out} ({len(result)} rows)")
    recent = result[result["fiscal_year"] >= 2020]
    if not recent.empty:
        print(f"\n--- D06: Profit vs Revenue Concentration (2020+) ---")
        for m in ["revenue", "operating_income", "net_income"]:
            sub = recent[recent["metric"] == m]
            if not sub.empty:
                print(f"  {m:25s} Gini={sub['gini'].mean():.3f}, Top1%={sub['top1'].mean():.1%}, Top10%={sub['top10'].mean():.1%}")

if __name__ == "__main__": run()
