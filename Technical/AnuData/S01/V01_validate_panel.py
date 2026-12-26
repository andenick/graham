#!/usr/bin/env python3
"""
V01: Panel Data Validation for Graham Securities Analysis.

Validates graham_base.parquet for data quality: null coverage, types,
sign checks, magnitude checks, duplicates, temporal coverage.

Output: console report + S01/data/V01_validation_report.csv
"""

import re
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
BASE_PATH = DATA_DIR / "graham_base.parquet"
SCREEN_PATH = DATA_DIR / "defensive_screen.csv"
REPORT_PATH = DATA_DIR / "V01_validation_report.csv"

NON_NEGATIVE_COLS = [
    "revenue", "total_assets", "current_assets", "total_liabilities",
    "current_liabilities", "shares_outstanding", "shares_out_bs",
    "capital_expenditures", "depreciation_amortization",
]

POSITIVE_EXPECTED_COLS = ["total_assets"]

CORE_COLS = [
    "revenue", "operating_income", "net_income", "total_assets",
    "stockholders_equity", "eps_diluted",
]


def check_nulls(df: pd.DataFrame) -> pd.DataFrame:
    """Null audit: coverage % per column."""
    total = len(df)
    non_null = df.notna().sum()
    for col in df.select_dtypes(include=["object", "string"]).columns:
        non_null[col] = (df[col].notna() & (df[col] != "")).sum()

    stats = pd.DataFrame({
        "column": df.columns,
        "dtype": [str(df[c].dtype) for c in df.columns],
        "non_null": non_null.values.astype(int),
        "null": (total - non_null).values.astype(int),
        "coverage_pct": (non_null / total * 100).round(1).values,
    })
    return stats.sort_values("coverage_pct")


def check_duplicates(df: pd.DataFrame) -> tuple[str, int]:
    """Check for duplicate (cik, fiscal_year) pairs."""
    dupes = df.duplicated(subset=["cik", "fiscal_year"], keep=False).sum()
    if dupes == 0:
        return "PASS", 0
    return "FAIL", dupes


def check_cik_format(df: pd.DataFrame) -> tuple[str, str]:
    """CIK should be 10-char zero-padded string."""
    valid = df["cik"].map(
        lambda value: isinstance(value, str) and re.fullmatch(r"[0-9]{10}", value) is not None
    )
    bad = len(df) - int(valid.sum())
    if bad:
        return "FAIL", f"{bad} CIKs are missing or are not strings of ten ASCII digits"

    return "PASS", "All CIKs are 10-char zero-padded strings"


def check_sign(df: pd.DataFrame) -> list[dict]:
    """Revenue, total_assets, shares should be non-negative."""
    results = []
    for col in NON_NEGATIVE_COLS:
        if col not in df.columns:
            continue
        valid = df[col].dropna()
        neg = (valid < 0).sum()
        results.append({
            "column": col,
            "status": "PASS" if neg == 0 else "WARN",
            "negative_count": int(neg),
            "negative_pct": round(neg / len(valid) * 100, 2) if len(valid) > 0 else 0,
        })
    return results


def check_magnitude(df: pd.DataFrame) -> list[dict]:
    """Sanity checks on value ranges."""
    results = []

    if "revenue" in df.columns:
        rev = df["revenue"].dropna()
        median_rev = rev.median()
        results.append({
            "check": "revenue_median",
            "value": f"${median_rev:,.0f}",
            "status": "PASS" if 1e6 < median_rev < 1e12 else "WARN",
            "note": "Expected median revenue in millions-billions range",
        })

    if "total_assets" in df.columns:
        ta = df["total_assets"].dropna()
        zero_ta = (ta == 0).sum()
        results.append({
            "check": "total_assets_zero",
            "value": str(zero_ta),
            "status": "PASS" if zero_ta == 0 else "WARN",
            "note": f"{zero_ta} records with zero total_assets",
        })

    if "eps_diluted" in df.columns:
        eps = df["eps_diluted"].dropna()
        extreme = ((eps > 10000) | (eps < -10000)).sum()
        results.append({
            "check": "eps_extreme",
            "value": str(extreme),
            "status": "PASS" if extreme == 0 else "WARN",
            "note": f"{extreme} records with |EPS| > $10,000",
        })

    return results


def check_temporal(df: pd.DataFrame) -> pd.DataFrame:
    """Companies-per-year distribution."""
    yearly = df.groupby("fiscal_year").agg(
        companies=("cik", "nunique"),
        records=("cik", "count"),
    ).reset_index()
    yearly["status"] = yearly["companies"].apply(
        lambda x: "PASS" if x >= 100 else "WARN"
    )
    return yearly


def check_referential_integrity(df: pd.DataFrame) -> tuple[str, str]:
    """Every CIK in defensive_screen.csv should exist in graham_base."""
    if not SCREEN_PATH.exists():
        return "SKIP", "defensive_screen.csv not found"

    screen = pd.read_csv(SCREEN_PATH, dtype={"cik": str})
    screen_ciks = set(screen["cik"].unique())
    base_ciks = set(df["cik"].unique())
    missing = screen_ciks - base_ciks

    if not missing:
        return "PASS", f"All {len(screen_ciks)} screen CIKs found in base"
    return "FAIL", f"{len(missing)} screen CIKs missing from base"


def check_core_coverage(df: pd.DataFrame) -> list[dict]:
    """Coverage of core analytical columns (the ones most scripts depend on)."""
    results = []
    for col in CORE_COLS:
        if col not in df.columns:
            results.append({"column": col, "status": "FAIL", "note": "Column missing"})
            continue
        cov = df[col].notna().mean() * 100
        status = "PASS" if cov >= 80 else ("WARN" if cov >= 50 else "FAIL")
        results.append({
            "column": col,
            "coverage_pct": round(cov, 1),
            "status": status,
        })
    return results


def run() -> int:
    print("=" * 60)
    print("V01: Graham Panel Validation Report")
    print("=" * 60)

    df = pd.read_parquet(BASE_PATH)
    if df.empty or not {"cik", "fiscal_year"}.issubset(df.columns):
        print("[FAIL] Expected a nonempty panel with cik and fiscal_year columns")
        return 1
    if df["fiscal_year"].isna().any():
        print("[FAIL] Missing fiscal years must be resolved before grouping")
        return 1
    print(f"\nPanel: {len(df):,} records, {df['cik'].nunique():,} companies, {len(df.columns)} columns")
    print(f"Years: {df['fiscal_year'].min()} - {df['fiscal_year'].max()}")

    # 1. Null audit
    print(f"\n{'─' * 60}")
    print("1. NULL AUDIT")
    print(f"{'─' * 60}")
    null_report = check_nulls(df)
    low_cov = null_report[null_report["coverage_pct"] < 50]
    high_cov = null_report[null_report["coverage_pct"] >= 90]
    print(f"  Columns with >=90% coverage: {len(high_cov)} / {len(null_report)}")
    print(f"  Columns with <50% coverage:  {len(low_cov)} / {len(null_report)}")
    if not low_cov.empty:
        print(f"\n  Low-coverage columns:")
        for _, row in low_cov.iterrows():
            print(f"    {row['column']:35s} {row['coverage_pct']:5.1f}%")

    # 2. Duplicate check
    print(f"\n{'─' * 60}")
    print("2. DUPLICATE CHECK")
    print(f"{'─' * 60}")
    dupe_status, dupe_count = check_duplicates(df)
    print(f"  [{dupe_status}] Duplicate (cik, fiscal_year) pairs: {dupe_count}")

    # 3. CIK format
    print(f"\n{'─' * 60}")
    print("3. CIK FORMAT")
    print(f"{'─' * 60}")
    cik_status, cik_msg = check_cik_format(df)
    print(f"  [{cik_status}] {cik_msg}")

    # 4. Sign checks
    print(f"\n{'─' * 60}")
    print("4. SIGN CHECKS (non-negative expected)")
    print(f"{'─' * 60}")
    sign_results = check_sign(df)
    for r in sign_results:
        print(f"  [{r['status']}] {r['column']:30s} negatives: {r['negative_count']:,} ({r['negative_pct']:.2f}%)")

    # 5. Magnitude checks
    print(f"\n{'─' * 60}")
    print("5. MAGNITUDE CHECKS")
    print(f"{'─' * 60}")
    mag_results = check_magnitude(df)
    for r in mag_results:
        print(f"  [{r['status']}] {r['check']:25s} = {r['value']:>15s}  ({r['note']})")

    # 6. Core column coverage
    print(f"\n{'─' * 60}")
    print("6. CORE COLUMN COVERAGE")
    print(f"{'─' * 60}")
    core_results = check_core_coverage(df)
    for r in core_results:
        cov = r.get("coverage_pct", "N/A")
        print(f"  [{r['status']}] {r['column']:25s} {cov}%")

    # 7. Referential integrity
    print(f"\n{'─' * 60}")
    print("7. REFERENTIAL INTEGRITY")
    print(f"{'─' * 60}")
    ref_status, ref_msg = check_referential_integrity(df)
    print(f"  [{ref_status}] {ref_msg}")

    # 8. Temporal coverage
    print(f"\n{'─' * 60}")
    print("8. TEMPORAL COVERAGE")
    print(f"{'─' * 60}")
    temporal = check_temporal(df)
    thin_years = temporal[temporal["status"] == "WARN"]
    if thin_years.empty:
        print(f"  [PASS] All years have >= 100 companies")
    else:
        print(f"  [WARN] {len(thin_years)} years with < 100 companies:")
        for _, row in thin_years.iterrows():
            print(f"    {int(row['fiscal_year'])}: {int(row['companies'])} companies")

    peak = temporal.loc[temporal["companies"].idxmax()]
    print(f"  Peak year: {int(peak['fiscal_year'])} ({int(peak['companies']):,} companies)")
    print(f"  Latest year: {int(temporal['fiscal_year'].max())} ({int(temporal.iloc[-1]['companies']):,} companies)")

    # Save report
    null_report.to_csv(REPORT_PATH, index=False)
    print(f"\n{'=' * 60}")
    print(f"Validation report saved: {REPORT_PATH}")
    print(f"{'=' * 60}")

    failed = "FAIL" in (dupe_status, cik_status, ref_status) or any(
        result["status"] == "FAIL" for result in core_results + sign_results + mag_results
    )
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(run())
