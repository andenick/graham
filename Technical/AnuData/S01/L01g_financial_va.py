#!/usr/bin/env python3
"""
L01g: Financial firm value added correction.

Non-financial firms: value_added = gross_profit (revenue - COGS)
Financial firms: value_added = net_interest_income + operating_expenses - provisions
  (because financial revenue includes interest income, which is not value added)

Adds 'value_added' column to graham_base_clean.parquet.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import os
DATA_ROOT = Path(os.environ.get("DATA_ROOT", "data"))

DATA_DIR = Path(__file__).parent / "data"
CLEAN_PATH = DATA_DIR / "graham_base_clean.parquet"
BEA_DIR = DATA_ROOT / "BEA/data"


def find_bea_table(bea_dir: Path, table_id: str) -> Path:
    """Locate a BEA NIPA table CSV without assuming a local filename convention.

    Matches any CSV in `bea_dir` whose name contains the NIPA table id, so a file
    downloaded straight from BEA (``nipa_T11200_A_1929_2025.csv``) works, as does one
    carrying a local acquisition-date prefix (``[YYYY.MM.DD] nipa_T11200_...csv``).
    Returns the most recently modified match; if there is none, returns a nominal
    path that does not exist, so callers' ``.exists()`` guards behave as before.
    """
    matches = sorted(
        bea_dir.glob(f"*{table_id}*.csv"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return matches[0] if matches else bea_dir / f"nipa_{table_id}_A.csv"


# NIPA Table 1.12 (National Income by Type of Income) — see data/MANIFEST.md.
BEA_T11200 = find_bea_table(BEA_DIR, "T11200")

FINANCIAL_SECTORS = {"Financial Services", "Financials"}
FINANCIAL_SIC_RANGE = (6000, 6999)


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(CLEAN_PATH)
    print(f"Loaded {len(df):,} records, {len(df.columns)} columns")

    # Identify financial firms
    is_financial = df["sector"].isin(FINANCIAL_SECTORS)
    if "sic" in df.columns:
        sic_num = pd.to_numeric(df["sic"], errors="coerce")
        is_financial = is_financial | (sic_num.between(*FINANCIAL_SIC_RANGE))

    n_fin = is_financial.sum()
    n_nonfin = (~is_financial).sum()
    print(f"\nFinancial: {n_fin:,} rows ({df.loc[is_financial, 'cik'].nunique():,} firms)")
    print(f"Non-financial: {n_nonfin:,} rows")

    # Non-financial: value_added = gross_profit
    df["value_added"] = np.nan
    nf_mask = ~is_financial & df["gross_profit"].notna()
    df.loc[nf_mask, "value_added"] = df.loc[nf_mask, "gross_profit"]
    print(f"\nNon-financial VA (gross_profit): {nf_mask.sum():,} rows filled")

    # Financial: primary method = net_interest_income + operating_expenses - provision
    method_log = []

    # Method 1: net_interest_income + operating_expenses - provision_for_loan_losses
    if "net_interest_income" in df.columns:
        fin_m1 = (
            is_financial
            & df["net_interest_income"].notna()
            & df["operating_expenses"].notna()
        )
        prov = df["provision_for_loan_losses"].fillna(0) if "provision_for_loan_losses" in df.columns else 0
        df.loc[fin_m1, "value_added"] = (
            df.loc[fin_m1, "net_interest_income"]
            + df.loc[fin_m1, "operating_expenses"]
            - (prov[fin_m1] if isinstance(prov, pd.Series) else 0)
        )
        n_m1 = fin_m1.sum()
        print(f"Financial VA method 1 (NII + OpEx - Prov): {n_m1:,} rows")
        method_log.append(("net_interest_income + opex - provision", n_m1))
    else:
        n_m1 = 0

    # Method 2: operating_income + sga_expense (fallback)
    fin_m2 = is_financial & df["value_added"].isna() & df["operating_income"].notna() & df["sga_expense"].notna()
    df.loc[fin_m2, "value_added"] = df.loc[fin_m2, "operating_income"] + df.loc[fin_m2, "sga_expense"]
    n_m2 = fin_m2.sum()
    print(f"Financial VA method 2 (OI + SGA, fallback): {n_m2:,} rows")
    method_log.append(("operating_income + sga_expense", n_m2))

    # Method 3: gross_profit (last resort for financials too)
    fin_m3 = is_financial & df["value_added"].isna() & df["gross_profit"].notna()
    df.loc[fin_m3, "value_added"] = df.loc[fin_m3, "gross_profit"]
    n_m3 = fin_m3.sum()
    print(f"Financial VA method 3 (gross_profit, last resort): {n_m3:,} rows")
    method_log.append(("gross_profit (last resort)", n_m3))

    # Summary
    va_coverage = df["value_added"].notna().sum()
    print(f"\nTotal VA coverage: {va_coverage:,} / {len(df):,} ({va_coverage/len(df)*100:.1f}%)")

    # Validate against BEA NIPA
    if BEA_T11200.exists():
        print("\n--- BEA NIPA Validation ---")
        bea = pd.read_csv(BEA_T11200)
        nipa_nfc_gva = bea[bea["LineDescription"].str.contains("Gross value added of nonfinancial", na=False)]
        if not nipa_nfc_gva.empty:
            nipa_nfc_gva = nipa_nfc_gva.copy()
            nipa_nfc_gva["year"] = nipa_nfc_gva["TimePeriod"].astype(str).str[:4].astype(int)
            nipa_nfc_gva["nipa_va"] = pd.to_numeric(
                nipa_nfc_gva["DataValue"].astype(str).str.replace(",", ""), errors="coerce"
            )
            nipa_nfc_gva = nipa_nfc_gva[~nipa_nfc_gva["TimePeriod"].astype(str).str.contains("Q")]

            panel_va = (
                df[~is_financial]
                .groupby("fiscal_year")["value_added"]
                .sum()
                .reset_index()
            )
            panel_va.columns = ["year", "panel_va"]

            compare = panel_va.merge(
                nipa_nfc_gva[["year", "nipa_va"]].drop_duplicates("year"),
                on="year", how="inner"
            )
            if not compare.empty:
                # NIPA is in millions, panel is in raw dollars
                compare["nipa_va_dollars"] = compare["nipa_va"] * 1e6
                compare["coverage_pct"] = compare["panel_va"] / compare["nipa_va_dollars"] * 100
                recent = compare[compare["year"] >= 2015]
                if not recent.empty:
                    print(f"  Panel NFC VA / NIPA NFC GVA (2015+): {recent['coverage_pct'].mean():.1f}%")
                    for _, row in recent.tail(3).iterrows():
                        print(f"    {int(row['year'])}: panel={row['panel_va']/1e12:.2f}T, NIPA={row['nipa_va_dollars']/1e12:.2f}T, coverage={row['coverage_pct']:.1f}%")

    # Save methodology log
    sector_va = df.groupby("sector").agg(
        n_firms=("cik", "nunique"),
        va_coverage=("value_added", lambda x: x.notna().sum()),
        va_total=("value_added", "sum"),
    ).reset_index()
    sector_va["coverage_pct"] = (sector_va["va_coverage"] / df.groupby("sector").size().values * 100).round(1)
    sector_va["is_financial"] = sector_va["sector"].isin(FINANCIAL_SECTORS)
    sector_va.to_csv(DATA_DIR / "va_methodology.csv", index=False)
    print(f"\nSaved: {DATA_DIR / 'va_methodology.csv'}")

    # Save back to panel
    df.to_parquet(CLEAN_PATH, index=False)
    print(f"Saved: {CLEAN_PATH} ({len(df.columns)} columns)")


if __name__ == "__main__":
    run()
