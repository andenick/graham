#!/usr/bin/env python3
"""
L01l: CUSIP-CIK crosswalk — extract from companyfacts.zip dei namespace.
"""

import json, zipfile
from pathlib import Path
import pandas as pd
import os
DATA_ROOT = Path(os.environ.get("DATA_ROOT", "data"))

DATA_DIR = Path(__file__).parent / "data"
CLEAN_PATH = DATA_DIR / "graham_base_clean.parquet"
COMPANYFACTS_PATH = DATA_ROOT / "XBRL_SUPERDATABASE/DATA/companyfacts.zip"


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    records = []
    n = 0
    with zipfile.ZipFile(COMPANYFACTS_PATH) as zf:
        entries = [e for e in zf.namelist() if e.endswith(".json")]
        print(f"Scanning {len(entries):,} files for CUSIP/EntityFileNumber ...")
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
            dei = data.get("facts", {}).get("dei", {})
            for concept in ["EntityFileNumber", "EntityRegistrantName", "TradingSymbol"]:
                info = dei.get(concept, {})
                for unit_entries in info.get("units", {}).values():
                    for obs in unit_entries:
                        val = obs.get("val")
                        if val and concept == "EntityFileNumber":
                            records.append({"cik": cik, "entity_file_number": str(val)})
                            break
                    break

    print(f"  Done: {len(records):,} CIKs with EntityFileNumber")

    if records:
        crosswalk = pd.DataFrame(records).drop_duplicates("cik")
        crosswalk.to_csv(DATA_DIR / "cusip_crosswalk.csv", index=False)
        print(f"Saved: cusip_crosswalk.csv ({len(crosswalk):,} CIKs)")

        # Merge into panel
        df = pd.read_parquet(CLEAN_PATH)
        if "entity_file_number" not in df.columns:
            df = df.merge(crosswalk, on="cik", how="left")
            n_filled = df["entity_file_number"].notna().sum()
            df.to_parquet(CLEAN_PATH, index=False)
            print(f"Panel updated: {n_filled:,} rows with entity_file_number ({n_filled/len(df)*100:.1f}%)")
    else:
        print("No CUSIP data found")


if __name__ == "__main__":
    run()
