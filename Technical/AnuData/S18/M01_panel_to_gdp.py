#!/usr/bin/env python3
"""
M01: Panel to GDP Mapping — how much of the US economy do 14,734 SEC filers represent?

Maps 15 firm-level income statement items to their NIPA national accounts
counterparts and computes coverage ratios over time.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import os
DATA_ROOT = Path(os.environ.get("DATA_ROOT", "data"))

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base.parquet"
NIPA_FILE = DATA_DIR / "M07_nipa_reference.parquet"
FRED_MACRO = Path(__file__).parent.parent / "S01" / "data" / "fred_macro.parquet"
BEA_DIR = DATA_ROOT / "BEA/data"
MIN_YEAR = 2008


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


# NIPA Table 1.12 (National Income by Type of Income) and Table 5.1 (Saving and
# Investment) — see data/MANIFEST.md for download links.
BEA_T11200 = find_bea_table(BEA_DIR, "T11200")
BEA_T50100 = find_bea_table(BEA_DIR, "T50100")


def load_nipa_line(bea_path: Path, line_desc: str) -> pd.Series:
    """Extract a single NIPA line item as annual series."""
    df = pd.read_csv(bea_path)
    line = df[df["LineDescription"] == line_desc].copy()
    if line.empty:
        return pd.Series(dtype=float)
    line["TimePeriod"] = line["TimePeriod"].astype(str)
    line["year"] = line["TimePeriod"].str[:4].astype(int)
    line["value"] = pd.to_numeric(line["DataValue"], errors="coerce")
    annual = line[~line["TimePeriod"].str.contains("Q")].drop_duplicates("year", keep="last")
    return annual.set_index("year")["value"]


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    df = df[df["fiscal_year"] >= MIN_YEAR]
    print(f"Loaded {len(df):,} records, {df['cik'].nunique():,} companies")

    # Load reference data
    nipa_ref = pd.read_parquet(NIPA_FILE) if NIPA_FILE.exists() else pd.DataFrame()
    fred = pd.read_parquet(FRED_MACRO) if FRED_MACRO.exists() else pd.DataFrame()

    # Load BEA NIPA line items
    nipa_lines = {}
    if BEA_T11200.exists():
        for desc, key in [
            ("Corporate profits with IVA and CCAdj", "nipa_corp_profits"),
            ("Taxes on corporate income", "nipa_corp_taxes"),
            ("Profits after tax with IVA and CCAdj", "nipa_profits_after_tax"),
            ("Net dividends", "nipa_net_dividends"),
            ("Undistributed profits with IVA and CCAdj", "nipa_undistributed"),
            ("Compensation of employees", "nipa_compensation"),
            ("Net interest and miscellaneous payments", "nipa_net_interest"),
            ("National income", "nipa_national_income"),
        ]:
            s = load_nipa_line(BEA_T11200, desc)
            if not s.empty:
                nipa_lines[key] = s

    if BEA_T50100.exists():
        for desc, key in [
            ("Gross private domestic investment", "nipa_gpdi"),
            ("Net domestic investment", "nipa_net_investment"),
        ]:
            s = load_nipa_line(BEA_T50100, desc)
            if not s.empty:
                nipa_lines[key] = s

    print(f"NIPA lines loaded: {list(nipa_lines.keys())}")

    # Compute panel aggregates by year
    shares = df["shares_out_bs"].fillna(df["shares_outstanding"])

    results = []
    for year, grp in df.groupby("fiscal_year"):
        n_firms = grp["cik"].nunique()
        r = {"fiscal_year": year, "n_firms": n_firms}

        # Panel aggregates (in billions)
        r["panel_gross_output_bn"] = grp["revenue"].sum() / 1e9
        r["panel_value_added_bn"] = grp["gross_profit"].sum() / 1e9
        r["panel_compensation_bn"] = grp["sga_expense"].sum() / 1e9
        r["panel_operating_income_bn"] = grp["operating_income"].sum() / 1e9
        r["panel_depreciation_bn"] = grp["depreciation_amortization"].sum() / 1e9
        r["panel_gos_bn"] = (grp["operating_income"].fillna(0) + grp["depreciation_amortization"].fillna(0)).sum() / 1e9
        r["panel_corp_profits_bt_bn"] = grp["income_before_tax"].sum() / 1e9
        r["panel_corp_tax_bn"] = grp["income_tax_expense"].sum() / 1e9
        r["panel_corp_profits_at_bn"] = grp["net_income"].sum() / 1e9
        r["panel_interest_bn"] = grp["interest_expense"].sum() / 1e9
        r["panel_capex_bn"] = grp["capital_expenditures"].abs().sum() / 1e9
        r["panel_net_investment_bn"] = (grp["capital_expenditures"].abs() - grp["depreciation_amortization"].fillna(0).abs()).sum() / 1e9
        r["panel_total_assets_tn"] = grp["total_assets"].sum() / 1e12
        r["panel_equity_tn"] = grp["stockholders_equity"].sum() / 1e12

        div = grp["dividends_per_share"].fillna(0) * shares.reindex(grp.index).fillna(0)
        r["panel_dividends_bn"] = div.clip(lower=0).sum() / 1e9
        r["panel_buybacks_bn"] = grp["buyback_amount"].fillna(0).abs().sum() / 1e9
        r["panel_rd_bn"] = grp["rd_expense"].fillna(0).abs().sum() / 1e9

        # NIPA counterparts
        if not fred.empty and year in fred["year"].values:
            fr = fred[fred["year"] == year].iloc[0]
            r["nipa_gdp_bn"] = fr.get("bea_corporate_profits_bn", np.nan)  # this is actually corp profits
            # GDP from deflator context
        if not nipa_ref.empty and year in nipa_ref["year"].values:
            nr = nipa_ref[nipa_ref["year"] == year].iloc[0]
            r["nipa_gdi_bn"] = nr.get("gross_domestic_income_bn", np.nan)
            r["nipa_cfc_bn"] = nr.get("cfc_private_bn", np.nan)
            r["nipa_employment_k"] = nr.get("total_nonfarm_employment_k", np.nan)
            r["nipa_corp_taxes_bn"] = nr.get("corp_taxes_bn", np.nan)
            r["nipa_net_dividends_bn"] = nr.get("net_dividends_bn", np.nan)
            r["nipa_undistributed_bn"] = nr.get("undistributed_profits_bn", np.nan)
            r["nipa_net_interest_bn"] = nr.get("net_interest_bn", np.nan)
            r["nipa_compensation_bn"] = nr.get("compensation_bn", np.nan)

        for key, series in nipa_lines.items():
            if year in series.index:
                r[key + "_bn"] = series[year]

        results.append(r)

    out = pd.DataFrame(results)

    # Compute coverage ratios
    if "nipa_corp_profits_bn" in out.columns:
        out["coverage_corp_profits"] = out["panel_corp_profits_at_bn"] / (out["nipa_corp_profits_bn"])
    if "nipa_corp_taxes_bn" in out.columns:
        out["coverage_corp_tax"] = out["panel_corp_tax_bn"] / out["nipa_corp_taxes_bn"]
    if "nipa_net_dividends_bn" in out.columns:
        out["coverage_dividends"] = out["panel_dividends_bn"] / out["nipa_net_dividends_bn"]
    if "nipa_net_interest_bn" in out.columns:
        out["coverage_interest"] = out["panel_interest_bn"] / out["nipa_net_interest_bn"]
    if "nipa_gdi_bn" in out.columns:
        out["panel_share_of_gdi"] = out["panel_value_added_bn"] / out["nipa_gdi_bn"]
    if "nipa_gpdi_bn" in out.columns:
        out["coverage_investment"] = out["panel_capex_bn"] / out["nipa_gpdi_bn"]
    if "nipa_cfc_bn" in out.columns:
        out["coverage_depreciation"] = out["panel_depreciation_bn"] / out["nipa_cfc_bn"]

    path = DATA_DIR / "M01_panel_vs_gdp.csv"
    out.to_csv(path, index=False)
    print(f"\nSaved: {path} ({len(out):,} rows, {len(out.columns)} columns)")

    # Print the macro mapping
    print(f"\n{'=' * 80}")
    print(f"PANEL vs NATIONAL ACCOUNTS MAPPING")
    print(f"{'=' * 80}")

    for _, row in out[out["fiscal_year"] >= 2020].iterrows():
        yr = int(row["fiscal_year"])
        print(f"\n--- FY{yr} ({int(row['n_firms']):,} firms) ---")
        print(f"  {'Panel Aggregate':40s}  {'Panel':>10s}  {'NIPA':>10s}  {'Coverage':>10s}")
        print(f"  {'-'*40}  {'-'*10}  {'-'*10}  {'-'*10}")

        mappings = [
            ("Gross Output (Revenue)", "panel_gross_output_bn", None, None),
            ("Value Added (Gross Profit)", "panel_value_added_bn", "nipa_gdi_bn", "panel_share_of_gdi"),
            ("Compensation (SGA)", "panel_compensation_bn", "nipa_compensation_bn", None),
            ("Operating Income", "panel_operating_income_bn", None, None),
            ("Depreciation", "panel_depreciation_bn", "nipa_cfc_bn", "coverage_depreciation"),
            ("Corp Tax", "panel_corp_tax_bn", "nipa_corp_taxes_bn", "coverage_corp_tax"),
            ("Corp Profits After Tax", "panel_corp_profits_at_bn", None, None),
            ("Dividends", "panel_dividends_bn", "nipa_net_dividends_bn", "coverage_dividends"),
            ("Interest Paid", "panel_interest_bn", "nipa_net_interest_bn", "coverage_interest"),
            ("Gross Investment (CapEx)", "panel_capex_bn", "nipa_gpdi_bn", "coverage_investment"),
            ("Net Investment", "panel_net_investment_bn", None, None),
            ("R&D", "panel_rd_bn", None, None),
            ("Buybacks", "panel_buybacks_bn", None, None),
        ]

        for label, panel_col, nipa_col, cov_col in mappings:
            pval = f"${row.get(panel_col, np.nan):,.0f}B" if pd.notna(row.get(panel_col)) else "N/A"
            nval = f"${row.get(nipa_col, np.nan):,.0f}B" if nipa_col and pd.notna(row.get(nipa_col)) else ""
            cval = f"{row.get(cov_col, np.nan):.0%}" if cov_col and pd.notna(row.get(cov_col)) else ""
            print(f"  {label:40s}  {pval:>10s}  {nval:>10s}  {cval:>10s}")


if __name__ == "__main__":
    run()
