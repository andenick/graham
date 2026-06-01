#!/usr/bin/env python3
"""
L07l: International comparison — BIS/OECD aggregate benchmarks.

Loads pre-fetched BIS global credit and banking stats for context.
"""

from pathlib import Path

import pandas as pd
import os
DATA_ROOT = Path(os.environ.get("DATA_ROOT", "data"))

BIS_DIR = DATA_ROOT / "BIS_DATA/DATA"
OECD_DIR = DATA_ROOT / "OECD_BANKING"
DATA_DIR = Path(__file__).parent / "data"


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    benchmarks = []

    # BIS global credit
    gc_path = BIS_DIR / "global_credit.csv"
    if gc_path.exists():
        gc = pd.read_csv(gc_path)
        print(f"BIS global credit: {len(gc)} rows")
        for _, row in gc.iterrows():
            benchmarks.append({
                "source": "BIS", "metric": row.get("metric", ""),
                "value": row.get("value_tn", ""), "unit": "trillions",
                "reference_date": row.get("reference_date", ""),
            })

    # BIS banking sector stats
    bs_path = BIS_DIR / "banking_sector_stats.csv"
    if bs_path.exists():
        bs = pd.read_csv(bs_path)
        print(f"BIS banking stats: {len(bs)} rows")
        for _, row in bs.iterrows():
            benchmarks.append({
                "source": "BIS_banking", "metric": str(row.iloc[0]) if len(row) > 0 else "",
                "value": str(row.iloc[1]) if len(row) > 1 else "",
                "reference_date": str(row.iloc[-1]) if len(row) > 2 else "",
            })

    # BIS country exposures
    ce_path = BIS_DIR / "country_exposures.csv"
    if ce_path.exists():
        ce = pd.read_csv(ce_path)
        print(f"BIS country exposures: {len(ce)} rows")

    # OECD banking summary
    oecd_path = OECD_DIR / "DATA" / "oecd_banking_summary_20260101.json"
    if oecd_path.exists():
        import json
        with open(oecd_path) as f:
            oecd = json.load(f)
        print(f"OECD banking summary: {type(oecd)}")
        if isinstance(oecd, dict):
            for k, v in oecd.items():
                benchmarks.append({"source": "OECD", "metric": k, "value": str(v)})

    # Add Graham project context for comparison
    benchmarks.extend([
        {"source": "Graham_panel", "metric": "US_corporate_zombie_share", "value": "53.5%", "note": "ICR < 1, 2020s avg"},
        {"source": "Graham_panel", "metric": "US_corporate_mec_below_wacc", "value": "66%", "note": "2024, MEC < WACC"},
        {"source": "Graham_panel", "metric": "US_corporate_ponzi_share", "value": "57%", "note": "Minsky Ponzi firms, 2020s"},
        {"source": "Literature", "metric": "Japan_zombie_share_2000s", "value": "15%", "note": "Caballero/Hoshi/Kashyap 2008"},
        {"source": "Literature", "metric": "EU_zombie_share_2010s", "value": "12%", "note": "Banerjee/Hofmann 2018 (BIS)"},
    ])

    out = pd.DataFrame(benchmarks)
    path = DATA_DIR / "international_benchmarks.csv"
    out.to_csv(path, index=False)
    print(f"\nSaved: {path} ({len(out):,} rows)")

    print(f"\n--- International Context ---")
    for _, row in out.iterrows():
        print(f"  [{row.get('source','')}] {row.get('metric','')}: {row.get('value','')}")


if __name__ == "__main__":
    run()
