#!/usr/bin/env python3
"""
L01i: Deep pre-2008 backfill from companyfacts.zip.

Re-scans ALL companies in companyfacts.zip for pre-2008 annual data,
filling the sparse pre-2008 portion of the panel (currently 2,505 rows
with 0.8% total_assets coverage).
"""

import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import os
DATA_ROOT = Path(os.environ.get("DATA_ROOT", "data"))

DATA_DIR = Path(__file__).parent / "data"
CLEAN_PATH = DATA_DIR / "graham_base_clean.parquet"
COMPANYFACTS_PATH = DATA_ROOT / "XBRL_SUPERDATABASE/DATA/companyfacts.zip"
REGISTRY_PATH = DATA_ROOT / "XBRL_SUPERDATABASE/DATA/exports/company_registry.csv"
INDUSTRY_PATH = DATA_ROOT / "XBRL_SUPERDATABASE/DATA/groupings/industry_groupings.csv"

TARGET_CONCEPTS = {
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
    "PropertyPlantAndEquipmentNet": "ppe_net",
    "Goodwill": "goodwill",
    "IntangibleAssetsNetExcludingGoodwill": "intangible_assets",
    "Revenues": "revenue",
    "RevenueFromContractWithCustomerExcludingAssessedTax": "revenue",
    "CostOfRevenue": "cost_of_revenue",
    "CostOfGoodsAndServicesSold": "cost_of_revenue",
    "GrossProfit": "gross_profit",
    "OperatingExpenses": "operating_expenses",
    "OperatingIncomeLoss": "operating_income",
    "InterestExpense": "interest_expense",
    "IncomeLossFromContinuingOperationsBeforeIncomeTaxesExtraordinaryItemsNoncontrollingInterest": "income_before_tax",
    "IncomeTaxExpenseBenefit": "income_tax_expense",
    "NetIncomeLoss": "net_income",
    "EarningsPerShareBasic": "eps_basic",
    "EarningsPerShareDiluted": "eps_diluted",
    "CommonStockSharesOutstanding": "shares_out_bs",
    "SellingGeneralAndAdministrativeExpense": "sga_expense",
    "ResearchAndDevelopmentExpense": "rd_expense",
    "DepreciationDepletionAndAmortization": "depreciation_amortization",
    "DepreciationAndAmortization": "depreciation_amortization",
    "PaymentsToAcquirePropertyPlantAndEquipment": "capital_expenditures",
    "NetCashProvidedByUsedInOperatingActivities": "operating_cash_flow",
    "NetCashProvidedByUsedInInvestingActivities": "investing_cash_flow",
    "NetCashProvidedByUsedInFinancingActivities": "financing_cash_flow",
    "PaymentsForRepurchaseOfCommonStock": "buyback_amount",
    "ShareBasedCompensation": "stock_comp",
    "NetInterestIncome": "net_interest_income",
    "ProvisionForLoanLossesExpensed": "provision_for_loan_losses",
}

MAX_YEAR = 2007


def extract_pre2008_from_zip(existing_ciks: set) -> pd.DataFrame:
    """Extract pre-2008 data from ALL companies in companyfacts.zip."""
    rows = []
    n_processed = 0
    n_with_data = 0

    with zipfile.ZipFile(COMPANYFACTS_PATH, "r") as zf:
        entries = [e for e in zf.namelist() if e.endswith(".json")]
        print(f"  Scanning {len(entries):,} company files for pre-{MAX_YEAR + 1} data ...")

        for entry in entries:
            n_processed += 1
            if n_processed % 3000 == 0:
                print(f"  {n_processed:,}/{len(entries):,} scanned, {n_with_data:,} with pre-{MAX_YEAR + 1} data, {len(rows):,} facts")

            cik = entry.replace("CIK", "").replace(".json", "").zfill(10)

            try:
                with zf.open(entry) as f:
                    raw = f.read()
                    if len(raw) < 50:
                        continue
                    data = json.loads(raw)
            except Exception:
                continue

            us_gaap = data.get("facts", {}).get("us-gaap", {})
            company_has_data = False

            for concept, info in us_gaap.items():
                if concept not in TARGET_CONCEPTS:
                    continue
                col_name = TARGET_CONCEPTS[concept]

                for unit, observations in info.get("units", {}).items():
                    if unit not in ("USD", "shares", "USD/shares", "pure"):
                        continue
                    for obs in observations:
                        form = obs.get("form", "")
                        if form not in ("10-K", "10-K/A", "20-F"):
                            continue

                        end_date = obs.get("end", "")
                        if not end_date or len(end_date) < 4:
                            continue

                        try:
                            year = int(end_date[:4])
                        except ValueError:
                            continue

                        if year > MAX_YEAR or year < 1980:
                            continue

                        fp = obs.get("fp", "")
                        if fp and fp not in ("FY", "CY"):
                            continue

                        val = obs.get("val")
                        if val is None:
                            continue

                        rows.append({
                            "cik": cik,
                            "fiscal_year": year,
                            "col": col_name,
                            "val": float(val),
                        })
                        company_has_data = True

            if company_has_data:
                n_with_data += 1

    print(f"  Done: {n_processed:,} files, {n_with_data:,} with pre-{MAX_YEAR + 1} data, {len(rows):,} total facts")
    return pd.DataFrame(rows) if rows else pd.DataFrame()


def pivot_facts(facts: pd.DataFrame) -> pd.DataFrame:
    """Pivot extracted facts into firm-year rows."""
    if facts.empty:
        return pd.DataFrame()

    # Deduplicate: keep last value per (cik, year, col)
    facts = facts.sort_values(["cik", "fiscal_year", "col"]).drop_duplicates(
        subset=["cik", "fiscal_year", "col"], keep="last"
    )

    # Pivot
    pivoted = facts.pivot_table(index=["cik", "fiscal_year"], columns="col", values="val", aggfunc="last")
    pivoted = pivoted.reset_index()
    pivoted.columns.name = None

    return pivoted


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(CLEAN_PATH)
    print(f"Loaded panel: {len(df):,} rows, {df['cik'].nunique():,} firms, {len(df.columns)} cols")

    # Pre-2008 baseline
    pre08 = df[df["fiscal_year"] <= MAX_YEAR]
    print(f"\nPre-{MAX_YEAR + 1} baseline:")
    print(f"  Rows: {len(pre08):,} ({len(pre08)/len(df)*100:.1f}%)")
    for col in ["total_assets", "revenue", "operating_income", "roa", "ppe_net"]:
        if col in pre08.columns:
            pct = pre08[col].notna().mean() * 100
            print(f"  {col}: {pct:.1f}% coverage")

    existing_ciks = set(df["cik"].unique())

    # Extract from companyfacts.zip
    print(f"\n--- Extracting pre-{MAX_YEAR + 1} data from companyfacts.zip ---")
    facts = extract_pre2008_from_zip(existing_ciks)

    if facts.empty:
        print("No pre-2008 data found in companyfacts.zip")
        return

    # Pivot to firm-year rows
    new_data = pivot_facts(facts)
    print(f"\nPivoted: {len(new_data):,} firm-year observations, {new_data['cik'].nunique():,} firms")

    # Load sector/industry classifications
    sectors = pd.DataFrame()
    if INDUSTRY_PATH.exists():
        ig = pd.read_csv(INDUSTRY_PATH, dtype=str)
        ig["cik"] = ig["cik"].str.zfill(10)
        sectors = ig[["cik", "sector", "industry"]].drop_duplicates("cik")

    # --- Fill existing pre-2008 rows ---
    print("\n--- Filling existing pre-2008 rows ---")
    n_filled = 0
    merge_key = ["cik", "fiscal_year"]

    for col in new_data.columns:
        if col in merge_key:
            continue
        if col not in df.columns:
            continue

        # Find rows in panel that are pre-2008 and have NaN for this column
        mask = (df["fiscal_year"] <= MAX_YEAR) & df[col].isna()
        if mask.sum() == 0:
            continue

        # Merge new values
        fill_data = new_data[["cik", "fiscal_year", col]].dropna(subset=[col])
        if fill_data.empty:
            continue

        before = df[col].notna().sum()
        merged = df[mask][merge_key].merge(fill_data, on=merge_key, how="left")
        filled_mask = merged[col].notna()
        if filled_mask.any():
            df.loc[mask, col] = merged[col].values
            after = df[col].notna().sum()
            delta = after - before
            if delta > 0:
                n_filled += delta

    print(f"  Filled {n_filled:,} values in existing rows")

    # --- Add new rows for firms not in panel ---
    new_ciks = set(new_data["cik"].unique()) - existing_ciks
    if new_ciks:
        new_rows = new_data[new_data["cik"].isin(new_ciks)].copy()
        new_rows["fiscal_period"] = "FY"

        # Add sector/industry
        if not sectors.empty:
            new_rows = new_rows.merge(sectors, on="cik", how="left")
            new_rows["sector"] = new_rows["sector"].fillna("Unknown")
            new_rows["industry"] = new_rows["industry"].fillna("Unknown")

        # Align columns
        for col in df.columns:
            if col not in new_rows.columns:
                new_rows[col] = np.nan

        new_rows = new_rows[df.columns]
        df = pd.concat([df, new_rows], ignore_index=True)
        print(f"  Added {len(new_rows):,} new rows from {len(new_ciks):,} new firms")

    # Add new rows for existing firms with new year observations.
    # This runs whether or not new firms were found above: it used to sit in an
    # `else` branch, so finding even one new firm skipped it.
    existing_pairs = set(zip(df["cik"], df["fiscal_year"]))
    add_rows = new_data[
        ~new_data.apply(lambda r: (r["cik"], r["fiscal_year"]) in existing_pairs, axis=1)
    ].copy()

    if not add_rows.empty:
        add_rows["fiscal_period"] = "FY"
        if not sectors.empty:
            add_rows = add_rows.merge(sectors, on="cik", how="left")
            # Fill sector from existing panel data for this CIK
            cik_sectors = df.drop_duplicates("cik")[["cik", "sector", "industry"]]
            for col in ["sector", "industry"]:
                if col in add_rows.columns:
                    add_rows[col] = add_rows[col].fillna(
                        add_rows["cik"].map(cik_sectors.set_index("cik")[col])
                    )

        for col in df.columns:
            if col not in add_rows.columns:
                add_rows[col] = np.nan

        add_rows = add_rows[df.columns]
        df = pd.concat([df, add_rows], ignore_index=True)
        print(f"  Added {len(add_rows):,} new firm-year rows for existing firms")

    # --- Recompute derived ratios ---
    print("\n--- Recomputing derived ratios for enriched rows ---")
    mask = df["fiscal_year"] <= MAX_YEAR

    # ROA
    can_roa = mask & df["net_income"].notna() & df["total_assets"].notna() & (df["total_assets"] > 0) & df["roa"].isna()
    df.loc[can_roa, "roa"] = df.loc[can_roa, "net_income"] / df.loc[can_roa, "total_assets"]
    print(f"  ROA: {can_roa.sum():,} values computed")

    # ROE
    can_roe = mask & df["net_income"].notna() & df["stockholders_equity"].notna() & (df["stockholders_equity"].abs() > 0) & df["roe"].isna()
    df.loc[can_roe, "roe"] = df.loc[can_roe, "net_income"] / df.loc[can_roe, "stockholders_equity"]
    print(f"  ROE: {can_roe.sum():,} values computed")

    # D/E
    can_de = mask & df["total_liabilities"].notna() & df["stockholders_equity"].notna() & (df["stockholders_equity"].abs() > 0) & df["debt_to_equity"].isna()
    df.loc[can_de, "debt_to_equity"] = df.loc[can_de, "total_liabilities"] / df.loc[can_de, "stockholders_equity"]
    print(f"  D/E: {can_de.sum():,} values computed")

    # Gross margin
    can_gm = mask & df["gross_profit"].notna() & df["revenue"].notna() & (df["revenue"] > 0) & df["gross_margin"].isna()
    df.loc[can_gm, "gross_margin"] = df.loc[can_gm, "gross_profit"] / df.loc[can_gm, "revenue"]
    print(f"  Gross margin: {can_gm.sum():,} values computed")

    # Operating margin
    can_om = mask & df["operating_income"].notna() & df["revenue"].notna() & (df["revenue"] > 0) & df["operating_margin"].isna()
    df.loc[can_om, "operating_margin"] = df.loc[can_om, "operating_income"] / df.loc[can_om, "revenue"]
    print(f"  Operating margin: {can_om.sum():,} values computed")

    # Sort
    df = df.sort_values(["cik", "fiscal_year"]).reset_index(drop=True)

    # Save
    df.to_parquet(CLEAN_PATH, index=False)
    print(f"\nSaved: {CLEAN_PATH}")
    print(f"  Total: {len(df):,} rows, {df['cik'].nunique():,} firms, {len(df.columns)} cols")

    # Post-backfill stats
    pre08_after = df[df["fiscal_year"] <= MAX_YEAR]
    print(f"\nPre-{MAX_YEAR + 1} after backfill:")
    print(f"  Rows: {len(pre08_after):,} ({len(pre08_after)/len(df)*100:.1f}%)")
    for col in ["total_assets", "revenue", "operating_income", "roa", "ppe_net", "net_income"]:
        if col in pre08_after.columns:
            pct = pre08_after[col].notna().mean() * 100
            print(f"  {col}: {pct:.1f}% coverage")

    # Save log
    log_data = {
        "pre2008_rows_before": len(pre08),
        "pre2008_rows_after": len(pre08_after),
        "values_filled_existing": n_filled,
        "new_rows_added": len(df) - 119919,
        "total_panel_rows": len(df),
    }
    pd.DataFrame([log_data]).to_csv(DATA_DIR / "backfill_log.csv", index=False)
    print(f"Saved: backfill_log.csv")


if __name__ == "__main__":
    run()
