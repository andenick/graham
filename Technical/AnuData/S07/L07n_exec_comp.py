#!/usr/bin/env python3
"""
L07n: Executive compensation from SEC EDGAR XBRL.

Extracts CEO pay ratio (CeoCompensationRatio) and stock-based compensation
intensity from companyfacts.zip.
"""

import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import os
DATA_ROOT = Path(os.environ.get("DATA_ROOT", "data"))

DATA_DIR = Path(__file__).parent / "data"
CLEAN_PATH = Path(__file__).parent.parent / "S01" / "data" / "graham_base_clean.parquet"
COMPANYFACTS_PATH = DATA_ROOT / "XBRL_SUPERDATABASE/DATA/companyfacts.zip"

COMP_CONCEPTS = {
    "CeoCompensationRatio": "ceo_pay_ratio",
    "PayRatio": "ceo_pay_ratio",
    "CeoAnnualTotalCompensation": "ceo_total_comp",
    "MedianAnnualTotalCompensation": "median_worker_comp",
}


def extract_comp_from_zip() -> pd.DataFrame:
    """Extract compensation data from companyfacts.zip."""
    records = []
    n_processed = 0

    with zipfile.ZipFile(COMPANYFACTS_PATH, "r") as zf:
        json_files = [f for f in zf.namelist() if f.endswith(".json")]
        print(f"Scanning {len(json_files):,} company files for compensation data ...")

        for fname in json_files:
            n_processed += 1
            if n_processed % 5000 == 0:
                print(f"  Processed {n_processed:,}/{len(json_files):,}, found {len(records):,} records")

            try:
                with zf.open(fname) as f:
                    data = json.loads(f.read())
            except Exception:
                continue

            cik = str(data.get("cik", "")).zfill(10)
            facts = data.get("facts", {})

            for taxonomy in ["us-gaap", "dei"]:
                tax_facts = facts.get(taxonomy, {})
                for concept, col_name in COMP_CONCEPTS.items():
                    if concept not in tax_facts:
                        continue
                    units = tax_facts[concept].get("units", {})
                    for unit_type, entries in units.items():
                        for entry in entries:
                            fp = entry.get("fp", "")
                            if fp not in ("FY", "CY"):
                                continue
                            val = entry.get("val")
                            if val is None:
                                continue
                            fy = entry.get("fy")
                            if fy is None:
                                end = entry.get("end", "")
                                if len(end) >= 4:
                                    fy = int(end[:4])
                                else:
                                    continue
                            records.append({
                                "cik": cik,
                                "fiscal_year": int(fy),
                                "metric": col_name,
                                "value": float(val),
                                "unit": unit_type,
                            })

    print(f"  Done. {len(records):,} compensation records from {n_processed:,} files")
    return pd.DataFrame(records)


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Extract from XBRL
    comp = extract_comp_from_zip()

    if comp.empty:
        print("No compensation data found in XBRL.")
        # Still compute stock_comp_ratio from panel
        df = pd.read_parquet(CLEAN_PATH)
        if "stock_comp" in df.columns and "sga_expense" in df.columns:
            mask = df["stock_comp"].notna() & df["sga_expense"].notna() & (df["sga_expense"] > 0)
            df.loc[mask, "stock_comp_ratio"] = df.loc[mask, "stock_comp"] / (
                df.loc[mask, "stock_comp"] + df.loc[mask, "sga_expense"]
            )
            n = mask.sum()
            print(f"Computed stock_comp_ratio for {n:,} rows")
            result = df[mask][["cik", "fiscal_year", "stock_comp", "sga_expense", "stock_comp_ratio"]].copy()
            result.to_csv(DATA_DIR / "exec_comp_stock_ratio.csv", index=False)
        return

    # Pivot to wide format
    pay_ratio = comp[comp["metric"] == "ceo_pay_ratio"][["cik", "fiscal_year", "value"]].copy()
    pay_ratio = pay_ratio.rename(columns={"value": "ceo_pay_ratio"})
    pay_ratio = pay_ratio.drop_duplicates(subset=["cik", "fiscal_year"], keep="last")

    ceo_comp = comp[comp["metric"] == "ceo_total_comp"][["cik", "fiscal_year", "value"]].copy()
    ceo_comp = ceo_comp.rename(columns={"value": "ceo_total_comp"})
    ceo_comp = ceo_comp.drop_duplicates(subset=["cik", "fiscal_year"], keep="last")

    worker_comp = comp[comp["metric"] == "median_worker_comp"][["cik", "fiscal_year", "value"]].copy()
    worker_comp = worker_comp.rename(columns={"value": "median_worker_comp"})
    worker_comp = worker_comp.drop_duplicates(subset=["cik", "fiscal_year"], keep="last")

    # Merge all
    result = pay_ratio
    if not ceo_comp.empty:
        result = result.merge(ceo_comp, on=["cik", "fiscal_year"], how="outer")
    if not worker_comp.empty:
        result = result.merge(worker_comp, on=["cik", "fiscal_year"], how="outer")

    # Add stock_comp_ratio from panel
    df = pd.read_parquet(CLEAN_PATH)
    if "stock_comp" in df.columns and "sga_expense" in df.columns:
        mask = df["stock_comp"].notna() & df["sga_expense"].notna() & (df["sga_expense"] > 0)
        stock_ratio = df.loc[mask, ["cik", "fiscal_year", "stock_comp", "sga_expense"]].copy()
        stock_ratio["stock_comp_ratio"] = stock_ratio["stock_comp"] / (
            stock_ratio["stock_comp"] + stock_ratio["sga_expense"]
        )
        result = result.merge(
            stock_ratio[["cik", "fiscal_year", "stock_comp_ratio"]],
            on=["cik", "fiscal_year"], how="outer"
        )

    # Save
    result.to_parquet(DATA_DIR / "exec_comp.parquet", index=False)
    print(f"\nSaved: {DATA_DIR / 'exec_comp.parquet'} ({len(result):,} records)")

    # CEO pay ratio summary
    if "ceo_pay_ratio" in result.columns:
        pr = result["ceo_pay_ratio"].dropna()
        print(f"\nCEO Pay Ratio: {len(pr):,} observations")
        print(f"  Median: {pr.median():.0f}x")
        print(f"  Mean: {pr.mean():.0f}x")
        print(f"  Range: {pr.min():.0f}x - {pr.max():.0f}x")
        print(f"  Companies: {result.loc[result['ceo_pay_ratio'].notna(), 'cik'].nunique()}")

    # Summary by year
    if "ceo_pay_ratio" in result.columns:
        yearly = result.dropna(subset=["ceo_pay_ratio"]).groupby("fiscal_year").agg(
            n_firms=("cik", "nunique"),
            median_ratio=("ceo_pay_ratio", "median"),
            mean_ratio=("ceo_pay_ratio", "mean"),
        ).reset_index()
        yearly.to_csv(DATA_DIR / "ceo_pay_ratio.csv", index=False)
        print(f"Saved: {DATA_DIR / 'ceo_pay_ratio.csv'}")
        print(f"\nBy year:")
        for _, row in yearly.iterrows():
            print(f"  {int(row['fiscal_year'])}: {int(row['n_firms'])} firms, median={row['median_ratio']:.0f}x")


if __name__ == "__main__":
    run()
