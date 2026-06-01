#!/usr/bin/env python3
"""
H03: SIC Code Migration — are firms actually moving sectors or just reclassifying?

Tests whether D13 "sectoral recomposition" is real capital flow or
SIC reclassification artifact.
"""

from pathlib import Path

import pandas as pd
import os
DATA_ROOT = Path(os.environ.get("DATA_ROOT", "data"))

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base.parquet"
REGISTRY = DATA_ROOT / "XBRL_SUPERDATABASE/DATA/exports/company_registry.csv"
MIN_YEAR = 2008


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE, columns=["cik", "fiscal_year", "sector", "total_assets"])
    df = df[df["fiscal_year"] >= MIN_YEAR]
    print(f"Loaded {len(df):,} records")

    # Track sector changes per firm over time
    df = df.sort_values(["cik", "fiscal_year"])
    df["prev_sector"] = df.groupby("cik")["sector"].shift(1)
    df["sector_changed"] = (df["sector"] != df["prev_sector"]) & df["prev_sector"].notna()

    # How many firms change sector?
    changes = df[df["sector_changed"]]
    print(f"Sector changes: {len(changes):,} firm-years ({len(changes)/len(df):.1%})")
    print(f"Unique firms that changed: {changes['cik'].nunique():,}")

    # Migration matrix
    migration = changes.groupby(["prev_sector", "sector"]).size().reset_index(name="count")
    migration = migration.sort_values("count", ascending=False)

    p1 = DATA_DIR / "H03_sic_migration.csv"
    migration.to_csv(p1, index=False)
    print(f"Saved: {p1} ({len(migration):,} rows)")

    # What fraction of sector asset change is due to reclassification?
    results = []
    for sector in df["sector"].unique():
        for year in sorted(df["fiscal_year"].unique())[1:]:
            in_sector = df[(df["sector"] == sector) & (df["fiscal_year"] == year)]
            prev_year = df[(df["sector"] == sector) & (df["fiscal_year"] == year - 1)]

            # Firms entering this sector via reclassification
            entering = changes[(changes["sector"] == sector) & (changes["fiscal_year"] == year)]
            # Firms leaving this sector via reclassification
            leaving = changes[(changes["prev_sector"] == sector) & (changes["fiscal_year"] == year)]

            reclass_assets_in = in_sector[in_sector["cik"].isin(entering["cik"])]["total_assets"].sum()
            reclass_assets_out = prev_year[prev_year["cik"].isin(leaving["cik"])]["total_assets"].sum()

            total_change = in_sector["total_assets"].sum() - prev_year["total_assets"].sum()
            reclass_change = reclass_assets_in - reclass_assets_out

            results.append({
                "sector": sector, "fiscal_year": year,
                "total_asset_change_bn": total_change / 1e9,
                "reclass_asset_change_bn": reclass_change / 1e9,
                "reclass_share": reclass_change / total_change if abs(total_change) > 1e6 else 0,
                "firms_entering": len(entering), "firms_leaving": len(leaving),
            })

    detail = pd.DataFrame(results)
    p2 = DATA_DIR / "H03_reclass_impact.csv"
    detail.to_csv(p2, index=False)
    print(f"Saved: {p2} ({len(detail):,} rows)")

    # Summary
    print(f"\n--- Top Sector Migrations ---")
    for _, row in migration.head(10).iterrows():
        print(f"  {row['prev_sector']:25s} → {row['sector']:25s}  n={row['count']}")

    recent = detail[detail["fiscal_year"] >= 2020]
    if not recent.empty:
        median_reclass = recent["reclass_share"].abs().median()
        print(f"\n  Median reclassification share of asset changes (2020+): {median_reclass:.1%}")
        if median_reclass > 0.3:
            print(f"  WARNING: >30% of sector asset changes are reclassification artifacts")
        else:
            print(f"  Reclassification is minor — sectoral recomposition appears genuine")


if __name__ == "__main__":
    run()
