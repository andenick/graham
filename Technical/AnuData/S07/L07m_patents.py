#!/usr/bin/env python3
"""
L07m: USPTO Patent Data via PatentsView API.

Matches top firms by revenue to patent assignees.
Tests innovation-vs-financialization: do buyback-heavy firms patent less?
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import os
DATA_ROOT = Path(os.environ.get("DATA_ROOT", "data"))

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base_clean.parquet"
PATENTSVIEW_URL = "https://api.patentsview.org/patents/query"
MAX_FIRMS = 500
RATE_LIMIT_SLEEP = 1.5


def clean_company_name(name: str) -> str:
    """Strip common suffixes for matching."""
    if not isinstance(name, str):
        return ""
    for suffix in [" Inc.", " Inc", " Corp.", " Corp", " Co.", " Co",
                   " LLC", " Ltd.", " Ltd", " L.P.", " LP",
                   " Group", " Holdings", " International",
                   ", Inc.", ", Inc", ", Corp.", ", Corp"]:
        if name.endswith(suffix):
            name = name[:-len(suffix)]
    return name.strip()


def query_patentsview(company_name: str, min_date: str = "2008-01-01") -> dict:
    """Query PatentsView API for patents by assignee organization."""
    clean_name = clean_company_name(company_name)
    if not clean_name or len(clean_name) < 3:
        return {"n_patents": 0, "n_citations": 0}

    query = {
        "q": {
            "_and": [
                {"_contains": {"assignees.assignee_organization": clean_name}},
                {"_gte": {"patent_date": min_date}},
            ]
        },
        "f": ["patent_number", "patent_date", "patent_num_cited_by_us_patents"],
        "o": {"per_page": 1, "page": 1},
        "s": [{"patent_date": "desc"}],
    }

    try:
        resp = requests.post(PATENTSVIEW_URL, json=query, timeout=30)
        if resp.status_code == 200:
            data = resp.json()
            total = data.get("total_patent_count", 0)
            patents = data.get("patents", [])
            citations = sum(
                int(p.get("patent_num_cited_by_us_patents", 0) or 0)
                for p in patents
            )
            return {"n_patents": total, "n_citations": citations}
        return {"n_patents": 0, "n_citations": 0, "error": f"HTTP {resp.status_code}"}
    except Exception as e:
        return {"n_patents": 0, "n_citations": 0, "error": str(e)}


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    print(f"Loaded {len(df):,} records")

    # Get top firms by revenue
    recent = df[df["fiscal_year"] >= 2020]
    firm_rev = recent.groupby("cik").agg(
        company_name=("company_name", "first") if "company_name" in df.columns else ("cik", "first"),
        total_revenue=("revenue", "sum"),
        sector=("sector", "first"),
    ).reset_index()
    firm_rev = firm_rev.sort_values("total_revenue", ascending=False).head(MAX_FIRMS)
    print(f"Top {len(firm_rev)} firms by revenue selected for patent matching")

    # Check if company_name is available
    if "company_name" not in df.columns:
        # Try to load from company_registry
        registry_path = DATA_ROOT / "XBRL_SUPERDATABASE/DATA/exports/company_registry.csv"
        if registry_path.exists():
            reg = pd.read_csv(registry_path, dtype=str)
            if "cik" in reg.columns and "company_name" in reg.columns:
                name_map = reg.drop_duplicates("cik").set_index("cik")["company_name"]
                firm_rev["company_name"] = firm_rev["cik"].map(name_map)
                print(f"  Loaded {firm_rev['company_name'].notna().sum()} company names from registry")

    firms_with_names = firm_rev[firm_rev["company_name"].notna()]
    if firms_with_names.empty:
        print("ERROR: No company names available for patent matching")
        print("Creating empty output files")
        pd.DataFrame(columns=["cik", "company_name", "n_patents"]).to_parquet(
            DATA_DIR / "patent_counts.parquet", index=False
        )
        return

    print(f"Querying PatentsView for {len(firms_with_names)} firms ...")
    results = []
    n_found = 0
    n_errors = 0

    for i, (_, row) in enumerate(firms_with_names.iterrows()):
        if i > 0 and i % 50 == 0:
            print(f"  Progress: {i}/{len(firms_with_names)}, found {n_found} with patents, {n_errors} errors")

        result = query_patentsview(row["company_name"])
        result["cik"] = row["cik"]
        result["company_name"] = row["company_name"]
        result["sector"] = row.get("sector", "Unknown")
        results.append(result)

        if result["n_patents"] > 0:
            n_found += 1
        if "error" in result:
            n_errors += 1

        time.sleep(RATE_LIMIT_SLEEP)

    print(f"\nDone: {n_found} firms with patents, {n_errors} errors")

    # Save results
    patent_df = pd.DataFrame(results)
    patent_df.to_parquet(DATA_DIR / "patent_counts.parquet", index=False)
    print(f"Saved: patent_counts.parquet ({len(patent_df)} records)")

    # Firm-level summary
    patent_df["has_patents"] = patent_df["n_patents"] > 0
    summary = patent_df.groupby("sector").agg(
        n_firms=("cik", "count"),
        firms_with_patents=("has_patents", "sum"),
        total_patents=("n_patents", "sum"),
        median_patents=("n_patents", "median"),
    ).reset_index()
    summary.to_csv(DATA_DIR / "patent_by_firm.csv", index=False)
    print(f"Saved: patent_by_firm.csv")

    # Top patenters
    print("\nTop 10 patenters:")
    top = patent_df.nlargest(10, "n_patents")
    for _, row in top.iterrows():
        print(f"  {row['company_name'][:40]:40s}: {row['n_patents']:,} patents")


if __name__ == "__main__":
    run()
