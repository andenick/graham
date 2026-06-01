#!/usr/bin/env python3
"""
D01: Profit rate distribution dynamics — kernel density evolution,
bimodality, polarization, tail weights.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base_clean.parquet"
MIN_YEAR = 2008
GRID_POINTS = 200
ROA_RANGE = (-0.5, 0.5)


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    df = df[df["fiscal_year"] >= MIN_YEAR].copy()
    df = df.dropna(subset=["roa"])
    df["roa"] = df["roa"].clip(*ROA_RANGE)
    print(f"Loaded {len(df):,} rows")

    grid = np.linspace(*ROA_RANGE, GRID_POINTS)
    density_rows = []
    stats_rows = []

    for year in sorted(df["fiscal_year"].unique()):
        roa = df[df["fiscal_year"] == year]["roa"].values
        if len(roa) < 50:
            continue

        # KDE
        kde = stats.gaussian_kde(roa, bw_method="silverman")
        density = kde(grid)
        for i, (g, d) in enumerate(zip(grid, density)):
            density_rows.append({"fiscal_year": year, "roa_grid": round(g, 4), "density": round(d, 6)})

        # Shape metrics
        sk = stats.skew(roa)
        ku = stats.kurtosis(roa, fisher=True)
        n = len(roa)
        bc = (sk**2 + 1) / (ku + 3 * (n - 1)**2 / ((n - 2) * (n - 3))) if n > 3 else np.nan

        p10, p25, p50, p75, p90 = np.percentile(roa, [10, 25, 50, 75, 90])
        left_tail = (roa < -0.10).mean()
        right_tail = (roa > 0.20).mean()

        stats_rows.append({
            "fiscal_year": year,
            "n_firms": len(roa),
            "mean": round(np.mean(roa), 4),
            "median": round(p50, 4),
            "std": round(np.std(roa), 4),
            "skewness": round(sk, 4),
            "kurtosis": round(ku, 4),
            "bimodality_coeff": round(bc, 4),
            "bimodal": bc > 5 / 9 if pd.notna(bc) else False,
            "p10": round(p10, 4),
            "p25": round(p25, 4),
            "p75": round(p75, 4),
            "p90": round(p90, 4),
            "iqr": round(p75 - p25, 4),
            "idr": round(p90 - p10, 4),
            "left_tail_pct": round(left_tail * 100, 1),
            "right_tail_pct": round(right_tail * 100, 1),
            "polarization_gap": round(p90 - p10, 4),
        })

    density_df = pd.DataFrame(density_rows)
    stats_df = pd.DataFrame(stats_rows)

    density_df.to_csv(DATA_DIR / "D01_density_evolution.csv", index=False)
    stats_df.to_csv(DATA_DIR / "D01_distribution_stats.csv", index=False)
    print(f"Saved: D01_density_evolution.csv ({len(density_df):,} points)")
    print(f"Saved: D01_distribution_stats.csv ({len(stats_df)} years)")

    # Polarization trend
    print("\n=== Distribution Evolution ===")
    for _, row in stats_df.iterrows():
        bm = "BIMODAL" if row["bimodal"] else ""
        print(f"  {int(row['fiscal_year'])}: median={row['median']:.3f}, IDR={row['idr']:.3f}, left_tail={row['left_tail_pct']:.1f}%, kurtosis={row['kurtosis']:.1f} {bm}")

    # Polarization test: regress IDR on year
    import statsmodels.api as sm
    X = sm.add_constant(stats_df["fiscal_year"])
    m = sm.OLS(stats_df["idr"], X).fit()
    print(f"\n  Polarization trend: β={m.params['fiscal_year']:.6f}/yr (p={m.pvalues['fiscal_year']:.4f})")
    if m.params["fiscal_year"] > 0 and m.pvalues["fiscal_year"] < 0.05:
        print("  → POLARIZATION CONFIRMED: profit rate distribution is widening")
    elif m.params["fiscal_year"] < 0 and m.pvalues["fiscal_year"] < 0.05:
        print("  → CONVERGENCE: profit rate distribution is narrowing")
    else:
        print("  → No significant trend")

    # Sector tail decomposition
    print("\n=== Sector Tail Contributions ===")
    recent = df[df["fiscal_year"] >= 2020]
    left = recent[recent["roa"] < -0.10]
    right = recent[recent["roa"] > 0.20]
    print(f"  Left tail (<-10% ROA): {len(left):,} firm-years")
    for sector, count in left["sector"].value_counts().head(5).items():
        print(f"    {sector[:30]:30s}: {count:,} ({count/len(left)*100:.1f}%)")
    print(f"  Right tail (>+20% ROA): {len(right):,} firm-years")
    for sector, count in right["sector"].value_counts().head(5).items():
        print(f"    {sector[:30]:30s}: {count:,} ({count/len(right)*100:.1f}%)")


if __name__ == "__main__":
    run()
