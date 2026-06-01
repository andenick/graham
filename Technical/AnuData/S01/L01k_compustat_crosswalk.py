#!/usr/bin/env python3
"""
L01k: SEC Frames augmentation — fill gaps from frames_annual_2019_2024.csv.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import os
DATA_ROOT = Path(os.environ.get("DATA_ROOT", "data"))

DATA_DIR = Path(__file__).parent / "data"
CLEAN_PATH = DATA_DIR / "graham_base_clean.parquet"
FRAMES_PATH = DATA_ROOT / "SEC/data/frames/frames_annual_2019_2024.csv"

CONCEPT_MAP = {
    "RevenueFromContractWithCustomerExcludingAssessedTax": "revenue",
    "Revenues": "revenue",
    "NetIncomeLoss": "net_income",
    "OperatingIncomeLoss": "operating_income",
    "Assets": "total_assets",
    "Liabilities": "total_liabilities",
    "StockholdersEquity": "stockholders_equity",
    "CostOfRevenue": "cost_of_revenue",
    "GrossProfit": "gross_profit",
}


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(CLEAN_PATH)
    print(f"Loaded {len(df):,} rows, {len(df.columns)} columns")

    if not FRAMES_PATH.exists():
        print(f"Frames file not found: {FRAMES_PATH}")
        return

    frames = pd.read_csv(FRAMES_PATH, dtype={"cik": str})
    print(f"Frames: {len(frames):,} rows")

    # Parse
    frames["cik"] = frames["cik"].astype(str).str.zfill(10)

    # Extract fiscal year from period column (e.g., "CY2019" -> 2019)
    if "period" in frames.columns:
        frames["fiscal_year"] = frames["period"].str.extract(r"(\d{4})").astype(float).astype("Int64")
    elif "end" in frames.columns:
        frames["fiscal_year"] = pd.to_datetime(frames["end"], errors="coerce").dt.year

    frames = frames.dropna(subset=["fiscal_year", "val", "concept"])

    n_filled_total = 0
    log_rows = []

    for concept, col_name in CONCEPT_MAP.items():
        if col_name not in df.columns:
            continue

        concept_data = frames[frames["concept"] == concept][["cik", "fiscal_year", "val"]].copy()
        concept_data = concept_data.drop_duplicates(subset=["cik", "fiscal_year"], keep="last")
        concept_data = concept_data.rename(columns={"val": f"{col_name}_frames"})

        if concept_data.empty:
            continue

        # Find NaN rows in panel for this column
        mask = df[col_name].isna() & df["fiscal_year"].between(2019, 2024)
        if mask.sum() == 0:
            continue

        # Merge
        before = df[col_name].notna().sum()
        merged = df.loc[mask, ["cik", "fiscal_year"]].merge(
            concept_data, on=["cik", "fiscal_year"], how="left"
        )

        fill_col = f"{col_name}_frames"
        filled = merged[fill_col].notna()
        if filled.any():
            df.loc[mask, col_name] = merged[fill_col].values
            after = df[col_name].notna().sum()
            delta = after - before
            n_filled_total += delta
            if delta > 0:
                print(f"  {col_name} ({concept}): +{delta:,} values filled")
                log_rows.append({"concept": concept, "column": col_name, "filled": delta})

    print(f"\nTotal values filled from SEC frames: {n_filled_total:,}")

    # Recompute ratios where filled
    mask_2019 = df["fiscal_year"].between(2019, 2024)
    for target, num, den in [("roa", "net_income", "total_assets"),
                              ("gross_margin", "gross_profit", "revenue"),
                              ("operating_margin", "operating_income", "revenue")]:
        can_fill = mask_2019 & df[target].isna() & df[num].notna() & df[den].notna() & (df[den] > 0)
        if can_fill.any():
            df.loc[can_fill, target] = df.loc[can_fill, num] / df.loc[can_fill, den]
            print(f"  Recomputed {target}: {can_fill.sum():,}")

    df.to_parquet(CLEAN_PATH, index=False)
    print(f"\nSaved: {CLEAN_PATH} ({len(df.columns)} columns)")

    if log_rows:
        pd.DataFrame(log_rows).to_csv(DATA_DIR / "frames_enrichment_log.csv", index=False)


if __name__ == "__main__":
    run()
