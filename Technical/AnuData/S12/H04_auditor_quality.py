#!/usr/bin/env python3
"""
H04: Auditor Quality — scan DEI namespace for auditor info.

Checks if companyfacts.zip DEI namespace contains auditor-related
concepts, then cross-references with earnings quality metrics.
"""

import json
import zipfile
from pathlib import Path

import pandas as pd
import os
DATA_ROOT = Path(os.environ.get("DATA_ROOT", "data"))

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base.parquet"
COMPANYFACTS = DATA_ROOT / "XBRL_SUPERDATABASE/DATA/companyfacts.zip"
FCF_FILE = Path(__file__).parent.parent / "S10" / "data" / "F01_firm_fcf.csv"

AUDITOR_CONCEPTS = [
    "AuditorName", "AuditorFirmId", "AuditorLocation",
]

BIG4 = {"deloitte", "pricewaterhousecoopers", "pwc", "ernst", "ey", "kpmg", "ernst & young"}


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    panel_ciks = set(pd.read_parquet(BASE, columns=["cik"])["cik"].unique())
    print(f"Panel CIKs: {len(panel_ciks):,}")

    rows = []
    processed = 0
    found = 0

    with zipfile.ZipFile(COMPANYFACTS, "r") as zf:
        entries = [e for e in zf.namelist() if e.endswith(".json")]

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
            for concept in AUDITOR_CONCEPTS:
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
                            "concept": concept,
                            "value": str(obs.get("val", "")),
                        })
                        found += 1

            processed += 1
            if processed % 3000 == 0:
                print(f"  Processed {processed:,}, found {found:,} auditor records")

    print(f"  Total: {processed:,} companies, {found:,} auditor records")

    if not rows:
        print("  No auditor data found in DEI namespace")
        print("  Auditor info requires SEC EDGAR full-text search (not available in XBRL)")

        # Fallback: create a stub with what we know
        stub = pd.DataFrame({
            "finding": ["DEI namespace does not contain auditor info for most filers",
                        "AuditorName concept added to XBRL in 2022 (SEC rule change)",
                        "For pre-2022 data, would need full-text parsing of 10-K filing headers"],
        })
        path = DATA_DIR / "H04_auditor_quality.csv"
        stub.to_csv(path, index=False)
        print(f"Saved stub: {path}")
        return

    auditors = pd.DataFrame(rows)
    auditors = auditors[auditors["concept"] == "AuditorName"] if "AuditorName" in auditors["concept"].values else auditors

    # Classify auditor tier
    if "value" in auditors.columns:
        auditors["auditor_lower"] = auditors["value"].str.lower()
        auditors["tier"] = "other"
        for big4_name in BIG4:
            auditors.loc[auditors["auditor_lower"].str.contains(big4_name, na=False), "tier"] = "Big4"

    path = DATA_DIR / "H04_auditor_quality.csv"
    auditors.to_csv(path, index=False)
    print(f"Saved: {path} ({len(auditors):,} rows)")

    if "tier" in auditors.columns:
        big4_pct = (auditors["tier"] == "Big4").mean()
        print(f"  Big 4 audited: {big4_pct:.0%}")

        # Cross with earnings quality
        if FCF_FILE.exists():
            fcf = pd.read_csv(FCF_FILE, dtype={"cik": str})
            merged = auditors.merge(fcf[["cik", "fiscal_year", "cash_conversion", "accrual_ratio"]].rename(
                columns={"fiscal_year": "year"}), on=["cik", "year"], how="inner")
            if not merged.empty:
                for tier in ["Big4", "other"]:
                    sub = merged[merged["tier"] == tier]
                    if len(sub) > 10:
                        print(f"  {tier:6s}: CC={sub['cash_conversion'].median():.2f}  "
                              f"AR={sub['accrual_ratio'].median():.3f}  n={len(sub)}")


if __name__ == "__main__":
    run()
