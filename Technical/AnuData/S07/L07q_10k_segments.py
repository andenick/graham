#!/usr/bin/env python3
"""
L07q: 10-K business segment extraction from companyfacts.zip.
"""

import json, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import os
DATA_ROOT = Path(os.environ.get("DATA_ROOT", "data"))

DATA_DIR = Path(__file__).parent / "data"
COMPANYFACTS_PATH = DATA_ROOT / "XBRL_SUPERDATABASE/DATA/companyfacts.zip"

SEGMENT_CONCEPTS = ["NumberOfReportableSegments", "NumberOfOperatingSegments",
                     "NumberOfReportingUnits"]


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    records = []
    n = 0
    with zipfile.ZipFile(COMPANYFACTS_PATH) as zf:
        entries = [e for e in zf.namelist() if e.endswith(".json")]
        print(f"Scanning {len(entries):,} files for segment data ...")
        for entry in entries:
            n += 1
            if n % 5000 == 0:
                print(f"  {n:,}/{len(entries):,}, found {len(records):,}")
            cik = entry.replace("CIK", "").replace(".json", "").zfill(10)
            try:
                with zf.open(entry) as f:
                    data = json.loads(f.read())
            except Exception:
                continue

            for ns in ["dei", "us-gaap"]:
                facts = data.get("facts", {}).get(ns, {})
                for concept in SEGMENT_CONCEPTS:
                    if concept not in facts:
                        continue
                    for unit_entries in facts[concept].get("units", {}).values():
                        for obs in unit_entries:
                            fp = obs.get("fp", "")
                            if fp not in ("FY", "CY"):
                                continue
                            val = obs.get("val")
                            fy = obs.get("fy")
                            if val is not None and fy is not None:
                                records.append({"cik": cik, "fiscal_year": int(fy),
                                                "concept": concept, "n_segments": int(val)})

    print(f"  Done: {len(records):,} segment observations")

    if not records:
        print("No segment data found")
        pd.DataFrame(columns=["cik", "fiscal_year", "n_segments"]).to_parquet(
            DATA_DIR / "business_segments.parquet", index=False)
        return

    seg = pd.DataFrame(records)
    seg = seg.drop_duplicates(subset=["cik", "fiscal_year", "concept"], keep="last")

    # Pivot: use max across concepts
    firm_seg = seg.groupby(["cik", "fiscal_year"])["n_segments"].max().reset_index()
    firm_seg["is_diversified"] = firm_seg["n_segments"] > 1

    firm_seg.to_parquet(DATA_DIR / "business_segments.parquet", index=False)
    print(f"Saved: business_segments.parquet ({len(firm_seg):,} firm-years)")
    print(f"  Diversified: {firm_seg['is_diversified'].mean()*100:.1f}%")
    print(f"  Median segments: {firm_seg['n_segments'].median():.0f}")
    print(f"  Max segments: {firm_seg['n_segments'].max()}")

    # Summary
    summary = firm_seg.groupby("n_segments").size().reset_index(name="count")
    summary.to_csv(DATA_DIR / "segment_diversification.csv", index=False)
    for _, row in summary.head(10).iterrows():
        print(f"  {int(row['n_segments'])} segments: {row['count']:,} firm-years")


if __name__ == "__main__":
    run()
