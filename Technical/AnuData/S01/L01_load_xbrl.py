#!/usr/bin/env python3
"""
L01: Load XBRL Superdatabase financial data for Graham Securities Analysis.

CANONICAL base-panel builder. This is the S01 step the rest of the pipeline
assumes; run it first. L01_build_xbrl_db.py is an optional alternative that
produces a compatible panel via a full DuckDB fact ingest — use that one only
if you also want the fact-level database. See the build chain in README.md.

Two-source strategy:
  1. Primary: financial_metrics.csv (preprocessed, 16,548 companies, 2011-2025)
     - Strong on income statement + cash flow
  2. Supplementary: companyfacts.zip (raw SEC EDGAR, 19,132 companies, 2008+)
     - Fills balance sheet gap + deep dividend history

Output: merged DataFrame saved to S01/data/graham_base.parquet
"""

import json
from datetime import date
import zipfile
from pathlib import Path

import pandas as pd
import os
DATA_ROOT = Path(os.environ.get("DATA_ROOT", "data"))

XBRL_ROOT = DATA_ROOT / "XBRL_SUPERDATABASE/DATA"
OUTPUT_DIR = Path(__file__).parent / "data"

METRICS_PATH = XBRL_ROOT / "exports" / "financial_metrics.csv"
REGISTRY_PATH = XBRL_ROOT / "exports" / "company_registry.csv"
COMPANYFACTS_PATH = XBRL_ROOT / "companyfacts.zip"
TICKERS_CACHE_PATH = DATA_ROOT / "XBRL_SUPERDATABASE/manifests/company_tickers_cache.json"
SECTOR_GROUPINGS_PATH = XBRL_ROOT / "groupings" / "sector_groupings.csv"
SP500_PATH = XBRL_ROOT / "universes" / "sp500_constituents.csv"
INDUSTRY_GROUPINGS_PATH = XBRL_ROOT / "groupings" / "industry_groupings.csv"
PRICES_PATH = OUTPUT_DIR / "annual_prices.parquet"

# XBRL concepts to extract from companyfacts.zip
# Maps XBRL concept name -> our column name
BALANCE_SHEET_CONCEPTS = {
    # Core balance sheet
    "Assets": "total_assets",
    "AssetsCurrent": "current_assets",
    "CashAndCashEquivalentsAtCarryingValue": "cash_and_equivalents",
    "Liabilities": "total_liabilities",
    "LiabilitiesCurrent": "current_liabilities",
    "LongTermDebt": "long_term_debt",
    "LongTermDebtNoncurrent": "long_term_debt",
    "StockholdersEquity": "stockholders_equity",
    "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest": "stockholders_equity",
    "RetainedEarningsAccumulatedDeficit": "retained_earnings",
    "CommonStockSharesOutstanding": "shares_out_bs",
    # Capital stock & intangibles
    "PropertyPlantAndEquipmentNet": "ppe_net",
    "Goodwill": "goodwill",
    "IntangibleAssetsNetExcludingGoodwill": "intangible_assets",
    "OperatingLeaseRightOfUseAsset": "lease_rou_asset",
    # Income statement supplements
    "SellingGeneralAndAdministrativeExpense": "sga_expense",
    "ResearchAndDevelopmentExpense": "rd_expense",
    "ShareBasedCompensation": "stock_comp",
    # Cash flow supplements
    "PaymentsForRepurchaseOfCommonStock": "buyback_amount",
    "StockRepurchasedDuringPeriodValue": "buyback_shares_value",
    # Revenue alternatives (fill gaps)
    "Revenues": "revenue_alt",
    "RevenueFromContractWithCustomerExcludingAssessedTax": "revenue_contract",
}

DIVIDEND_CONCEPTS = {
    "CommonStockDividendsPerShareDeclared": "div_per_share",
    "CommonStockDividendsPerShareCashPaid": "div_per_share",
    "DividendsCommonStock": "div_total",
    "DividendsCommonStockCash": "div_total",
    "PaymentsOfDividendsCommonStock": "div_total",
}
FRED_MACRO_PATH = OUTPUT_DIR / "fred_macro.parquet"

ALL_CONCEPTS = {**BALANCE_SHEET_CONCEPTS, **DIVIDEND_CONCEPTS}


# A 10-K can disclose quarterly amounts ending on the fiscal year-end.
# Keep roughly annual durations for flows, while retaining instant balances.
ANNUAL_FLOWS = {"sga_expense", "rd_expense", "stock_comp", "buyback_amount",
                "buyback_shares_value", "revenue_alt", "revenue_contract"}


def _annual(obs: dict) -> bool:
    try:
        days = (date.fromisoformat(obs["end"]) - date.fromisoformat(obs["start"])).days + 1
    except (KeyError, TypeError, ValueError):
        return False
    return 330 <= days <= 380


def load_ticker_mapping() -> pd.DataFrame:
    """Load CIK → ticker mapping from SEC company tickers cache (10,301 filers)."""
    print(f"Loading ticker mapping from {TICKERS_CACHE_PATH} ...")
    with open(TICKERS_CACHE_PATH) as f:
        data = json.load(f)

    rows = [{"cik": str(v["cik_str"]).zfill(10), "ticker_sec": v["ticker"]}
            for v in data.values() if v.get("ticker")]
    tickers = pd.DataFrame(rows).drop_duplicates(subset=["cik"], keep="first")
    print(f"  Tickers mapped: {len(tickers):,}")
    return tickers


def load_sector_classifications() -> pd.DataFrame:
    """Load sector classifications from 3 sources (priority order):
    1. sector_groupings.csv — 15,071 companies with SIC-based sector
    2. sp500_constituents.csv — 503 companies with authoritative GICS sector
    3. industry_groupings.csv — SIC → sector + industry + subsector
    """
    # Source 1: sector_groupings (broadest coverage)
    print(f"Loading sector classifications ...")
    sg = pd.read_csv(SECTOR_GROUPINGS_PATH, dtype={"cik": str})
    sg["cik"] = sg["cik"].str.zfill(10)
    sg = sg.rename(columns={"sector_group": "sector_sg"})
    non_unk = (sg["sector_sg"] != "Unknown").sum()
    print(f"  sector_groupings.csv: {len(sg):,} companies ({non_unk:,} with sector)")

    # Source 2: industry_groupings (more granular)
    ig = pd.read_csv(INDUSTRY_GROUPINGS_PATH, dtype={"cik": str})
    ig["cik"] = ig["cik"].str.zfill(10)
    ig = ig.rename(columns={"sector": "sector_ig", "industry": "industry_ig",
                             "subsector": "subsector_ig"})
    non_unk_ig = (ig["sector_ig"] != "Unknown").sum()
    print(f"  industry_groupings.csv: {len(ig):,} companies ({non_unk_ig:,} with sector)")

    # Source 3: S&P 500 GICS (most authoritative, but only ~503 companies)
    sp = pd.read_csv(SP500_PATH)
    sp["cik"] = sp["cik"].astype(str).str.zfill(10)
    sp = sp.rename(columns={"gics_sector": "sector_gics", "gics_sub_industry": "industry_gics",
                             "symbol": "ticker_sp500"})
    print(f"  sp500_constituents.csv: {len(sp):,} companies with GICS sector")

    # Merge all sources
    sectors = sg[["cik", "sector_sg"]].merge(
        ig[["cik", "sector_ig", "industry_ig", "subsector_ig"]],
        on="cik", how="outer"
    ).merge(
        sp[["cik", "sector_gics", "industry_gics"]],
        on="cik", how="outer"
    )

    # Priority: GICS > industry_groupings > sector_groupings
    sectors["sector_final"] = sectors["sector_gics"].fillna(
        sectors["sector_ig"].replace("Unknown", pd.NA)
    ).fillna(
        sectors["sector_sg"].replace("Unknown", pd.NA)
    ).fillna("Unknown")

    sectors["industry_final"] = sectors["industry_gics"].fillna(
        sectors["industry_ig"].replace("Unknown", pd.NA)
    ).fillna("Unknown")

    result = sectors[["cik", "sector_final", "industry_final"]].rename(
        columns={"sector_final": "sector", "industry_final": "industry"}
    ).drop_duplicates(subset=["cik"], keep="first")

    classified = (result["sector"] != "Unknown").sum()
    print(f"  Final: {classified:,} / {len(result):,} companies classified ({classified/len(result)*100:.1f}%)")

    return result


def load_financial_metrics() -> pd.DataFrame:
    """Load and clean the preprocessed financial metrics."""
    print(f"Loading {METRICS_PATH} ...")
    df = pd.read_csv(METRICS_PATH, dtype={"cik": str}, low_memory=False)
    df["cik"] = df["cik"].str.zfill(10)

    print(f"  Raw records: {len(df):,}")
    print(f"  Companies: {df['cik'].nunique():,}")
    print(f"  Columns: {len(df.columns)}")
    print(f"  Fiscal years: {df['fiscal_year'].min()} - {df['fiscal_year'].max()}")

    fy = df[df["fiscal_period"] == "FY"].copy()
    fy = fy.sort_values(["cik", "fiscal_year"]).drop_duplicates(
        subset=["cik", "fiscal_year"], keep="last"
    )
    valid_mask = (fy["fiscal_year"] >= 1980) & (fy["fiscal_year"] <= 2026)
    dropped = len(fy) - valid_mask.sum()
    fy = fy[valid_mask]
    if dropped > 0:
        print(f"  Dropped {dropped:,} records with invalid fiscal years")

    print(f"  Annual (FY) records after dedup + year filter: {len(fy):,}")
    return fy


def load_company_registry() -> pd.DataFrame:
    """Load company registry for sector/industry classification."""
    print(f"Loading {REGISTRY_PATH} ...")
    reg = pd.read_csv(REGISTRY_PATH, dtype={"cik": str})
    reg["cik"] = reg["cik"].str.zfill(10)
    print(f"  Companies in registry: {len(reg):,}")
    return reg


def extract_from_companyfacts(ciks: set[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Extract balance sheet + dividend data from companyfacts.zip in one pass.

    Returns:
        balance_sheet: DataFrame with (cik, year, total_assets, current_assets, ...)
        dividend_summary: DataFrame with (cik, div_years_paid, div_streak, ...)
    """
    if not COMPANYFACTS_PATH.exists():
        print(f"  WARNING: {COMPANYFACTS_PATH} not found")
        return pd.DataFrame(), pd.DataFrame()

    print(f"Extracting balance sheet + dividends from {COMPANYFACTS_PATH} ...")
    print(f"  Target concepts: {len(ALL_CONCEPTS)} XBRL tags")

    rows = []
    processed = 0
    matched = 0

    with zipfile.ZipFile(COMPANYFACTS_PATH, "r") as zf:
        entries = [e for e in zf.namelist() if e.endswith(".json")]
        print(f"  ZIP entries: {len(entries):,}")

        for entry in entries:
            cik_str = entry.replace("CIK", "").replace(".json", "").zfill(10)
            if cik_str not in ciks:
                continue

            try:
                with zf.open(entry) as f:
                    raw = f.read()
                    if len(raw) < 10:
                        continue
                    data = json.loads(raw)
            except (json.JSONDecodeError, KeyError):
                continue

            us_gaap = data.get("facts", {}).get("us-gaap", {})

            for concept, info in us_gaap.items():
                if concept not in ALL_CONCEPTS:
                    continue
                col_name = ALL_CONCEPTS[concept]
                for unit, observations in info.get("units", {}).items():
                    if unit not in ("USD", "shares", "USD/shares", "pure"):
                        continue
                    for obs in observations:
                        form = obs.get("form", "")
                        if form not in ("10-K", "10-K/A", "20-F"):
                            continue
                        if col_name in ANNUAL_FLOWS and (unit != "USD" or not _annual(obs)):
                            continue
                        rows.append({
                            "filed": obs.get("filed") or "",
                            "accession": obs.get("accn") or "",
                            "cik": cik_str,
                            "concept": concept,
                            "col": col_name,
                            "end": obs.get("end"),
                            "val": obs.get("val"),
                            "form": form,
                        })

            processed += 1
            if processed % 2000 == 0:
                print(f"  Processed {processed:,} companies, {len(rows):,} facts ...")

    print(f"  Processed {processed:,} companies total, {len(rows):,} facts extracted")

    if not rows:
        return pd.DataFrame(), pd.DataFrame()

    facts = pd.DataFrame(rows)
    facts["end"] = pd.to_datetime(facts["end"], errors="coerce")
    facts["year"] = facts["end"].dt.year.astype("Int64")
    facts = facts[(facts["year"] >= 1980) & (facts["year"] <= 2026)]

    # --- Balance Sheet ---
    bs_cols = set(BALANCE_SHEET_CONCEPTS.values())
    bs = facts[facts["col"].isin(bs_cols)].copy()
    bs = bs.sort_values(["cik", "year", "col", "end", "filed", "accession"]).drop_duplicates(
        subset=["cik", "year", "col"], keep="last"
    )
    if not bs.empty:
        balance_sheet = bs.pivot_table(
            index=["cik", "year"], columns="col", values="val", aggfunc="last"
        ).reset_index()
        balance_sheet.columns.name = None
        # Compute current_ratio from components
        if "current_assets" in balance_sheet.columns and "current_liabilities" in balance_sheet.columns:
            mask = balance_sheet["current_liabilities"] > 0
            balance_sheet.loc[mask, "current_ratio_cf"] = (
                balance_sheet.loc[mask, "current_assets"] / balance_sheet.loc[mask, "current_liabilities"]
            )
        print(f"  Balance sheet: {len(balance_sheet):,} company-years, "
              f"{balance_sheet['cik'].nunique():,} companies")
    else:
        balance_sheet = pd.DataFrame()

    # --- Dividends ---
    div_cols = set(DIVIDEND_CONCEPTS.values())
    div = facts[facts["col"].isin(div_cols)].copy()
    if not div.empty:
        dividend_summary = _build_dividend_summary(div)
        print(f"  Dividends: {dividend_summary['cik'].nunique():,} companies with history")
    else:
        dividend_summary = pd.DataFrame()

    return balance_sheet, dividend_summary


def _build_dividend_summary(div_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize dividend history per company."""
    annual = div_df.groupby(["cik", "year"]).agg(
        div_paid=("val", lambda x: (pd.to_numeric(x, errors="coerce") > 0).any())
    ).reset_index()

    summary = []
    for cik, grp in annual.groupby("cik"):
        paid_years = sorted(grp[grp["div_paid"]]["year"].dropna().astype(int).tolist())
        if not paid_years:
            continue

        streak = 1
        max_streak = 1
        for i in range(1, len(paid_years)):
            if paid_years[i] == paid_years[i - 1] + 1:
                streak += 1
                max_streak = max(max_streak, streak)
            else:
                streak = 1

        summary.append({
            "cik": cik,
            "div_years_paid": len(paid_years),
            "div_first_year": paid_years[0],
            "div_last_year": paid_years[-1],
            "div_streak": max_streak,
        })

    return pd.DataFrame(summary, columns=[
        "cik", "div_years_paid", "div_first_year", "div_last_year", "div_streak"
    ])


def run(skip_companyfacts: bool = False) -> pd.DataFrame:
    """Execute L01: load, clean, merge, save."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    metrics = load_financial_metrics()
    tickers = load_ticker_mapping()
    sectors = load_sector_classifications()

    merged = metrics.merge(tickers, on="cik", how="left")
    # Use SEC ticker as primary, fall back to registry ticker
    if "ticker" in merged.columns:
        merged["ticker"] = merged["ticker_sec"].fillna(merged["ticker"])
        merged.drop(columns=["ticker_sec"], inplace=True)
    else:
        merged.rename(columns={"ticker_sec": "ticker"}, inplace=True)

    merged = merged.merge(sectors, on="cik", how="left", suffixes=("_old", ""))
    # Drop old sector/industry if they exist
    for col in ["sector_old", "industry_old"]:
        if col in merged.columns:
            merged.drop(columns=[col], inplace=True)

    ticker_coverage = merged["ticker"].notna().sum()
    sector_coverage = (merged.get("sector", pd.Series(dtype=str)) != "Unknown").sum()
    print(f"\nMerged dataset: {len(merged):,} records, {merged['cik'].nunique():,} companies")
    print(f"  Ticker coverage: {ticker_coverage:,} / {len(merged):,} ({ticker_coverage/len(merged)*100:.1f}%)")
    print(f"  Sector coverage: {sector_coverage:,} / {len(merged):,} ({sector_coverage/len(merged)*100:.1f}%)")

    if not skip_companyfacts:
        all_ciks = set(merged["cik"].unique())
        balance_sheet, div_summary = extract_from_companyfacts(all_ciks)

        if not balance_sheet.empty:
            bs_cols_to_fill = [c for c in balance_sheet.columns
                               if c not in ("cik", "year") and c in merged.columns]
            bs_new_cols = [c for c in balance_sheet.columns
                          if c not in ("cik", "year") and c not in merged.columns]

            # Fill empty balance sheet columns from companyfacts
            if bs_cols_to_fill:
                merged = merged.merge(
                    balance_sheet[["cik", "year"] + bs_cols_to_fill].rename(
                        columns={c: f"{c}_cf" for c in bs_cols_to_fill}
                    ),
                    left_on=["cik", "fiscal_year"], right_on=["cik", "year"],
                    how="left"
                )
                for col in bs_cols_to_fill:
                    merged[col] = merged[col].fillna(merged[f"{col}_cf"])
                    merged.drop(columns=[f"{col}_cf"], inplace=True)
                if "year" in merged.columns and "fiscal_year" in merged.columns:
                    merged.drop(columns=["year"], inplace=True, errors="ignore")

            # Add new columns (e.g., current_ratio_cf, shares_out_bs)
            if bs_new_cols:
                merged = merged.merge(
                    balance_sheet[["cik", "year"] + bs_new_cols],
                    left_on=["cik", "fiscal_year"], right_on=["cik", "year"],
                    how="left"
                )
                if "year" in merged.columns and "fiscal_year" in merged.columns:
                    merged.drop(columns=["year"], inplace=True, errors="ignore")

            # Compute current_ratio from filled data if still empty
            if merged["current_ratio"].isna().all():
                mask = merged["current_liabilities"] > 0
                merged.loc[mask, "current_ratio"] = (
                    merged.loc[mask, "current_assets"] / merged.loc[mask, "current_liabilities"]
                )

            filled = merged[["total_assets", "current_assets", "stockholders_equity"]].notna().sum()
            print(f"  Balance sheet fill: total_assets={filled.get('total_assets', 0):,}, "
                  f"current_assets={filled.get('current_assets', 0):,}, "
                  f"equity={filled.get('stockholders_equity', 0):,}")

        if not div_summary.empty:
            merged = merged.merge(div_summary, on="cik", how="left")
            n_div = merged[merged["div_years_paid"].notna()]["cik"].nunique()
            print(f"  Companies with dividend history: {n_div:,}")
        else:
            for col in ["div_years_paid", "div_first_year", "div_last_year", "div_streak"]:
                merged[col] = None
    else:
        for col in ["div_years_paid", "div_first_year", "div_last_year", "div_streak"]:
            merged[col] = None
        print("  companyfacts.zip extraction skipped (--skip-companyfacts)")

    # Fill revenue gaps from alternative XBRL concepts
    if "revenue_alt" in merged.columns or "revenue_contract" in merged.columns:
        rev_before = merged["revenue"].notna().sum()
        if "revenue_contract" in merged.columns:
            merged["revenue"] = merged["revenue"].fillna(merged["revenue_contract"])
        if "revenue_alt" in merged.columns:
            merged["revenue"] = merged["revenue"].fillna(merged["revenue_alt"])
        rev_after = merged["revenue"].notna().sum()
        if rev_after > rev_before:
            print(f"  Revenue gap-fill: {rev_before:,} → {rev_after:,} (+{rev_after - rev_before:,})")

    # Merge FRED macro context if available (from L01c_fred_context.py)
    if FRED_MACRO_PATH.exists():
        print(f"\nMerging FRED macro context from {FRED_MACRO_PATH} ...")
        macro = pd.read_parquet(FRED_MACRO_PATH)
        merged = merged.merge(macro, left_on="fiscal_year", right_on="year", how="left")
        if "year" in merged.columns and "fiscal_year" in merged.columns:
            merged.drop(columns=["year"], inplace=True, errors="ignore")
        print(f"  FRED columns added: {[c for c in macro.columns if c != 'year']}")
    else:
        print(f"\n  No FRED macro data yet (run L01c_fred_context.py to fetch)")

    # Merge market prices if available (from L01b_fetch_prices.py)
    if PRICES_PATH.exists():
        print(f"\nMerging market prices from {PRICES_PATH} ...")
        prices = pd.read_parquet(PRICES_PATH)
        merged = merged.merge(prices, on=["ticker", "fiscal_year"], how="left")
        price_coverage = merged["close_price"].notna().sum()
        print(f"  Price coverage: {price_coverage:,} / {len(merged):,} ({price_coverage/len(merged)*100:.1f}%)")
    else:
        print(f"\n  No price data yet (run L01b_fetch_prices.py to fetch)")

    out_path = OUTPUT_DIR / "graham_base.parquet"
    merged.to_parquet(out_path, index=False)
    print(f"\nSaved: {out_path} ({out_path.stat().st_size / 1024 / 1024:.1f} MB)")

    print("\n--- L01 Summary ---")
    print(f"  Records: {len(merged):,}")
    print(f"  Companies: {merged['cik'].nunique():,}")
    print(f"  Years: {merged['fiscal_year'].min()} - {merged['fiscal_year'].max()}")
    print(f"  Sectors: {merged['sector'].nunique()}")
    cols_with_data = (merged.notna().sum() > 0).sum()
    print(f"  Columns with data: {cols_with_data}/{len(merged.columns)}")

    key_cols = ["revenue", "net_income", "eps_diluted", "total_assets",
                "current_assets", "stockholders_equity", "current_ratio",
                "dividends_per_share"]
    print("  Key column coverage:")
    for col in key_cols:
        if col in merged.columns:
            n = merged[col].notna().sum()
            pct = n / len(merged) * 100
            print(f"    {col}: {n:,} ({pct:.1f}%)")

    return merged


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="L01: Load XBRL data for Graham analysis")
    parser.add_argument("--skip-companyfacts", action="store_true",
                        help="Skip companyfacts.zip extraction (faster, no balance sheet)")
    parser.add_argument("--fast", action="store_true",
                        help="Alias for --skip-companyfacts (use cached parquet)")
    args = parser.parse_args()
    run(skip_companyfacts=args.skip_companyfacts or args.fast)
