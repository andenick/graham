#!/usr/bin/env python3
"""
L07g: Extract employee counts from companyfacts.zip DEI namespace.

The `dei` (Document and Entity Information) namespace contains
EntityNumberOfEmployees, which us-gaap does not.
"""

import json
import zipfile
from pathlib import Path

import pandas as pd
import os
DATA_ROOT = Path(os.environ.get("DATA_ROOT", "data"))

COMPANYFACTS = DATA_ROOT / "XBRL_SUPERDATABASE/DATA/companyfacts.zip"
DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base.parquet"

DEI_CONCEPTS = [
    "EntityNumberOfEmployees",
]


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    panel_ciks = set(pd.read_parquet(BASE, columns=["cik"])["cik"].unique())
    print(f"Panel CIKs: {len(panel_ciks):,}")

    rows = []
    processed = 0

    with zipfile.ZipFile(COMPANYFACTS, "r") as zf:
        entries = [e for e in zf.namelist() if e.endswith(".json")]
        print(f"ZIP entries: {len(entries):,}")

        for entry in entries:
            cik_str = entry.replace("CIK", "").replace(".json", "").zfill(10)
            if cik_str not in panel_ciks:
                continue

            try:
                with zf.open(entry) as f:
                    raw = f.read()
                    if len(raw) < 10:
                        continue
                    data = json.loads(raw)
            except (json.JSONDecodeError, KeyError):
                continue

            dei = data.get("facts", {}).get("dei", {})
            for concept in DEI_CONCEPTS:
                info = dei.get(concept)
                if not info:
                    continue
                for unit, observations in info.get("units", {}).items():
                    for obs in observations:
                        form = obs.get("form", "")
                        if form not in ("10-K", "10-K/A", "20-F"):
                            continue
                        end = obs.get("end", "")
                        if not end or len(end) < 4:
                            continue
                        rows.append({
                            "cik": cik_str,
                            "year": int(end[:4]),
                            "employee_count": obs.get("val"),
                        })

            processed += 1
            if processed % 2000 == 0:
                print(f"  Processed {processed:,}, found {len(rows):,} employee records")

    print(f"  Total: {processed:,} companies, {len(rows):,} records")

    if not rows:
        print("  No employee data found in DEI namespace")
        return

    emp = pd.DataFrame(rows)
    emp = emp.dropna(subset=["employee_count"])
    emp["employee_count"] = emp["employee_count"].astype(int)
    emp = emp[(emp["year"] >= 1980) & (emp["year"] <= 2026)]
    emp = emp.sort_values(["cik", "year"]).drop_duplicates(subset=["cik", "year"], keep="last")

    path = DATA_DIR / "employee_counts.parquet"
    emp.to_parquet(path, index=False)
    print(f"\nSaved: {path}")
    print(f"  Records: {len(emp):,}, Companies: {emp['cik'].nunique():,}")
    print(f"  Years: {emp['year'].min()}-{emp['year'].max()}")

    top = emp[emp["year"] == emp["year"].max()].nlargest(10, "employee_count")
    if not top.empty:
        print(f"\n  Top 10 employers ({top['year'].iloc[0]}):")
        for _, row in top.iterrows():
            print(f"    CIK {row['cik']}: {row['employee_count']:>10,}")


if __name__ == "__main__":
    run()
