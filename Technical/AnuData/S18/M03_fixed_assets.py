#!/usr/bin/env python3
"""
M03: BEA Fixed Asset Tables — replacement cost by industry.

Loads BEA FAT data (or constructs from NIPA) to compute
current-cost / historical-cost ratios for perpetual inventory adjustment.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd
import requests
DATA_ROOT = Path(os.environ.get("DATA_ROOT", "data"))

DATA_DIR = Path(__file__).parent / "data"
BEA_DIR = DATA_ROOT / "BEA/data"
BEA_API_KEY = os.environ.get("BEA_API_KEY", "")

SECTOR_NAICS_MAP = {
    "Information Technology": ["511", "334", "335"],
    "Health Care": ["621", "622", "623", "624"],
    "Financial Services": ["522", "523", "524", "525"],
    "Consumer Discretionary": ["441", "442", "443", "444", "445", "446", "447", "448", "451", "452", "453", "454"],
    "Industrials": ["331", "332", "333", "336", "337"],
    "Energy": ["211", "213", "324"],
    "Materials": ["311", "312", "313", "314", "321", "322", "325", "326", "327"],
    "Utilities": ["221"],
    "Real Estate": ["531"],
    "Communication Services": ["515", "517", "519"],
    "Consumer Staples": ["311", "312", "445", "446"],
}


def find_bea_table(bea_dir: Path, table_id: str) -> Path:
    """Locate a BEA NIPA table CSV without assuming a local filename convention.

    Matches any CSV in `bea_dir` whose name contains the NIPA table id, so a file
    downloaded straight from BEA (``nipa_T50100_A_1929_2025.csv``) works, as does one
    carrying a local acquisition-date prefix (``[YYYY.MM.DD] nipa_T50100_...csv``).
    Returns the most recently modified match; if there is none, returns a nominal
    path that does not exist, so callers' ``.exists()`` guards behave as before.
    """
    matches = sorted(
        bea_dir.glob(f"*{table_id}*.csv"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return matches[0] if matches else bea_dir / f"nipa_{table_id}_A.csv"


def load_bea_nipa_investment() -> pd.DataFrame:
    """Extract investment and depreciation from NIPA T50100."""
    # NIPA Table 5.1 (Saving and Investment) — see data/MANIFEST.md.
    t50100 = find_bea_table(BEA_DIR, "T50100")
    if not t50100.exists():
        return pd.DataFrame()

    df = pd.read_csv(t50100)
    df["TimePeriod"] = df["TimePeriod"].astype(str)
    df["year"] = df["TimePeriod"].str[:4].astype(int)
    df["value"] = pd.to_numeric(df["DataValue"].astype(str).str.replace(",", ""), errors="coerce")
    # Keep only annual data (no "Q" in TimePeriod)
    df = df[~df["TimePeriod"].str.contains("Q", na=False)]

    lines = {}
    for desc, key in [
        ("Gross private domestic investment", "gpdi"),
        ("Fixed investment", "fixed_investment"),
        ("Nonresidential", "nonresidential_investment"),
        ("Structures", "structures"),
        ("Equipment", "equipment"),
        ("Intellectual property products", "ip_products"),
        ("Residential", "residential_investment"),
        ("Change in private inventories", "inventory_change"),
        ("Net domestic investment", "net_investment"),
    ]:
        match = df[df["LineDescription"].str.strip() == desc]
        if not match.empty:
            lines[key] = match.set_index("year")["value"]

    if lines:
        result = pd.DataFrame(lines)
        result.index.name = "year"
        return result.reset_index()
    return pd.DataFrame()


def estimate_replacement_ratios(nipa_inv: pd.DataFrame) -> pd.DataFrame:
    """
    Estimate aggregate replacement cost ratio from NIPA data.

    Method: cumulative real investment (deflated) vs nominal gives
    an approximate current-cost / historical-cost ratio.
    """
    if nipa_inv.empty or "fixed_investment" not in nipa_inv.columns:
        return pd.DataFrame()

    nipa = nipa_inv[nipa_inv["year"] >= 1990].copy()

    # Compute implied depreciation: gross - net = depreciation
    if "net_investment" in nipa.columns and "fixed_investment" in nipa.columns:
        nipa["depreciation"] = nipa["fixed_investment"] - nipa["net_investment"]
    else:
        nipa["depreciation"] = nipa["fixed_investment"] * 0.07  # ~7% default

    # Perpetual inventory for aggregate economy
    nipa = nipa.sort_values("year").reset_index(drop=True)
    k_hist = [nipa.iloc[0]["fixed_investment"] * 10]  # rough initial stock
    for i in range(1, len(nipa)):
        delta = nipa.iloc[i]["depreciation"] / k_hist[-1] if k_hist[-1] > 0 else 0.07
        k_new = k_hist[-1] * (1 - delta) + nipa.iloc[i]["fixed_investment"]
        k_hist.append(k_new)
    nipa["k_historical"] = k_hist

    # Current-cost estimate: apply inflation adjustment
    # GDP deflator as proxy for asset price inflation
    fred_macro = Path(__file__).parent.parent / "S01" / "data" / "fred_macro.parquet"
    deflator = None
    if fred_macro.exists():
        macro = pd.read_parquet(fred_macro)
        for col in ["gdp_deflator", "GDPDEF", "deflator"]:
            if col in macro.columns:
                if "year" in macro.columns:
                    deflator = macro[["year", col]].dropna().rename(columns={col: "deflator"})
                elif "fiscal_year" in macro.columns:
                    deflator = macro[["fiscal_year", col]].dropna().rename(columns={"fiscal_year": "year", col: "deflator"})
                break

    if deflator is not None and not deflator.empty:
        nipa = nipa.merge(deflator, on="year", how="left")
        base_deflator = nipa.loc[nipa["year"] == 2017, "deflator"].values
        if len(base_deflator) > 0:
            nipa["deflator_ratio"] = nipa["deflator"] / base_deflator[0]
        else:
            nipa["deflator_ratio"] = 1.0
    else:
        # Assume ~2% annual inflation
        base_year = nipa["year"].min()
        nipa["deflator_ratio"] = 1.02 ** (nipa["year"] - base_year)

    nipa["k_current_cost"] = nipa["k_historical"] * nipa["deflator_ratio"]
    nipa["replacement_ratio"] = nipa["k_current_cost"] / nipa["k_historical"]

    return nipa[["year", "fixed_investment", "depreciation", "k_historical",
                  "k_current_cost", "replacement_ratio"]].copy()


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Try NIPA investment data
    print("Loading BEA NIPA investment data ...")
    nipa_inv = load_bea_nipa_investment()

    if not nipa_inv.empty and len(nipa_inv) > 5:
        print(f"NIPA investment: {len(nipa_inv)} years")
        nipa_inv.to_parquet(DATA_DIR / "bea_nipa_investment.parquet", index=False)
        ratios = estimate_replacement_ratios(nipa_inv)
    else:
        print("Local BEA tables are single-year snapshots. Using deflator-based approach.")
        # Construct replacement cost ratios from GDP deflator
        fred_macro = Path(__file__).parent.parent / "S01" / "data" / "fred_macro.parquet"
        ratios_list = []
        if fred_macro.exists():
            macro = pd.read_parquet(fred_macro)
            year_col = "year" if "year" in macro.columns else "fiscal_year"
            defl_col = next((c for c in ["gdp_deflator", "GDPDEF", "deflator"] if c in macro.columns), None)

            if defl_col and year_col in macro.columns:
                defl = macro[[year_col, defl_col]].dropna().drop_duplicates(year_col)
                defl.columns = ["year", "deflator"]
                defl = defl[defl["year"] >= 1990].sort_values("year").reset_index(drop=True)

                # Base year 2017
                base = defl.loc[defl["year"] == 2017, "deflator"]
                if not base.empty:
                    base_val = base.values[0]
                    defl["replacement_ratio"] = defl["deflator"] / base_val
                else:
                    defl["replacement_ratio"] = defl["deflator"] / defl["deflator"].iloc[0]

                # Simulated PIM aggregates
                defl["fixed_investment"] = np.nan
                defl["depreciation"] = np.nan
                defl["k_historical"] = np.nan
                defl["k_current_cost"] = np.nan
                ratios = defl[["year", "fixed_investment", "depreciation", "k_historical",
                               "k_current_cost", "replacement_ratio"]].copy()
                print(f"Deflator-based ratios: {len(ratios)} years")
            else:
                # Fallback: assume 2% annual inflation
                years = list(range(1990, 2026))
                ratios = pd.DataFrame({
                    "year": years,
                    "replacement_ratio": [1.02 ** (y - 2017) for y in years],
                    "fixed_investment": [np.nan] * len(years),
                    "depreciation": [np.nan] * len(years),
                    "k_historical": [np.nan] * len(years),
                    "k_current_cost": [np.nan] * len(years),
                })
                print("Using 2% inflation assumption for replacement ratios")
        else:
            years = list(range(1990, 2026))
            ratios = pd.DataFrame({
                "year": years,
                "replacement_ratio": [1.02 ** (y - 2017) for y in years],
                "fixed_investment": [np.nan] * len(years),
                "depreciation": [np.nan] * len(years),
                "k_historical": [np.nan] * len(years),
                "k_current_cost": [np.nan] * len(years),
            })
            print("Using 2% inflation assumption for replacement ratios")

    if not ratios.empty:
        ratios.to_parquet(DATA_DIR / "bea_fixed_assets.parquet", index=False)
        print(f"Saved: bea_fixed_assets.parquet ({len(ratios)} years)")

        # Print recent ratios
        recent = ratios[ratios["year"] >= 2010]
        print(f"\nReplacement cost ratios (current/historical):")
        for _, row in recent.iterrows():
            print(f"  {int(row['year'])}: {row['replacement_ratio']:.3f}")

        # Create sector-level ratios (uniform for now — proper FAT tables would differentiate)
        print("\nNote: Using aggregate ratio for all sectors (BEA FAT by industry requires API key)")
        sector_ratios = []
        for year in ratios["year"]:
            ratio_val = ratios.loc[ratios["year"] == year, "replacement_ratio"].values[0]
            for sector in SECTOR_NAICS_MAP.keys():
                sector_ratios.append({
                    "year": year,
                    "sector": sector,
                    "replacement_ratio": ratio_val,
                })

        sector_df = pd.DataFrame(sector_ratios)
        sector_df.to_csv(DATA_DIR / "replacement_cost_by_industry.csv", index=False)
        print(f"Saved: replacement_cost_by_industry.csv ({len(sector_df)} records)")
    else:
        print("Could not estimate replacement ratios")

    # Investment summary
    if "nonresidential_investment" in nipa_inv.columns:
        recent = nipa_inv[nipa_inv["year"] >= 2015]
        print(f"\nRecent nonresidential investment (billions):")
        for _, row in recent.iterrows():
            print(f"  {int(row['year'])}: ${row['nonresidential_investment']:,.0f}M")
            if "equipment" in row and pd.notna(row.get("equipment")):
                print(f"    Equipment: ${row['equipment']:,.0f}M, IP: ${row.get('ip_products', 0):,.0f}M")


if __name__ == "__main__":
    run()
