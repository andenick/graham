#!/usr/bin/env python3
"""
C04: Firm Size Distribution

Is the distribution becoming more skewed? Gini, P90/P50, top shares.
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base.parquet"


def _gini(x: np.ndarray) -> float:
    x = np.sort(x[x > 0])
    n = len(x)
    if n < 2:
        return 0.0
    index = np.arange(1, n + 1)
    return (2 * (index * x).sum() / (n * x.sum())) - (n + 1) / n


def analyze(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(subset=["revenue"])
    df = df[df["revenue"] > 0]

    results = []
    for year, grp in df.groupby("fiscal_year"):
        rev = grp["revenue"].values
        n = len(rev)
        if n < 50:
            continue

        sorted_rev = np.sort(rev)
        total = sorted_rev.sum()

        results.append({
            "fiscal_year": year,
            "n_firms": n,
            "total_revenue_tn": total / 1e12,
            "gini": _gini(rev),
            "p90_p50": np.percentile(rev, 90) / np.percentile(rev, 50),
            "p99_p50": np.percentile(rev, 99) / np.percentile(rev, 50),
            "top1_share": sorted_rev[-max(1, n // 100):].sum() / total,
            "top5_share": sorted_rev[-max(1, n // 20):].sum() / total,
            "top10_share": sorted_rev[-max(1, n // 10):].sum() / total,
            "median_revenue_m": np.median(rev) / 1e6,
            "mean_revenue_m": rev.mean() / 1e6,
        })

    return pd.DataFrame(results)


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    result = analyze(df)

    out = DATA_DIR / "C04_size_distribution.csv"
    result.to_csv(out, index=False)
    print(f"Saved: {out} ({len(result)} years)")

    print(f"\n--- C04: Firm Size Distribution ---")
    for s, e in [(2000, 2004), (2005, 2009), (2010, 2014), (2015, 2019), (2020, 2025)]:
        dec = result[(result["fiscal_year"] >= s) & (result["fiscal_year"] <= e)]
        if not dec.empty:
            print(f"  {s}-{e}: Gini={dec['gini'].mean():.3f}, "
                  f"Top 1%={dec['top1_share'].mean():.1%}, "
                  f"Top 10%={dec['top10_share'].mean():.1%}, "
                  f"P90/P50={dec['p90_p50'].mean():.0f}")


if __name__ == "__main__":
    run()
