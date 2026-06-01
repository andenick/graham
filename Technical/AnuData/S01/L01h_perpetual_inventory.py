#!/usr/bin/env python3
"""
L01h: Perpetual Inventory Method — construct firm-level capital stock.

K_t = (1-δ)*K_{t-1} + I_t

Adds columns: capital_stock_pi, capital_stock_rc, organic_comp_pi, profit_rate_pi
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
CLEAN_PATH = DATA_DIR / "graham_base_clean.parquet"
BEA_FA_PATH = Path(__file__).parent.parent / "S18" / "data" / "bea_fixed_assets.parquet"
REPLACEMENT_PATH = Path(__file__).parent.parent / "S18" / "data" / "replacement_cost_by_industry.csv"
DEFAULT_DELTA = 0.07


def compute_pim(group: pd.DataFrame) -> pd.DataFrame:
    """Compute PIM capital stock for a single firm."""
    group = group.sort_values("fiscal_year").copy()

    # Depreciation rate per firm
    dep = group["depreciation_amortization"].fillna(0)
    ppe = group["ppe_net"].fillna(0)
    denom = ppe + dep
    firm_delta = (dep / denom.where(denom > 0)).median()
    if pd.isna(firm_delta) or firm_delta <= 0 or firm_delta > 0.5:
        firm_delta = DEFAULT_DELTA

    # Investment = absolute capex
    group["investment"] = group["capital_expenditures"].fillna(0).abs()

    # Initial K = ppe_net for first year
    k_values = []
    k = group.iloc[0]["ppe_net"] if pd.notna(group.iloc[0]["ppe_net"]) and group.iloc[0]["ppe_net"] > 0 else 0

    for i, (_, row) in enumerate(group.iterrows()):
        if i == 0:
            k_values.append(max(k, row["investment"]))
        else:
            k = (1 - firm_delta) * k_values[-1] + row["investment"]
            k_values.append(max(k, 0))

    group["capital_stock_pi"] = k_values
    group["firm_delta"] = firm_delta
    return group


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(CLEAN_PATH)
    print(f"Loaded {len(df):,} records, {len(df.columns)} columns")

    # Check required columns
    required = ["ppe_net", "capital_expenditures", "depreciation_amortization"]
    for col in required:
        coverage = df[col].notna().sum()
        print(f"  {col}: {coverage:,} non-null ({coverage/len(df)*100:.1f}%)")

    # Apply PIM per firm
    print("\nComputing perpetual inventory capital stock ...")
    has_data = df.dropna(subset=["total_assets"])
    has_data = has_data[has_data["total_assets"] > 0]

    result_dfs = []
    n_firms = 0
    for cik, group in has_data.groupby("cik"):
        if len(group) >= 2:
            result_dfs.append(compute_pim(group))
            n_firms += 1
            if n_firms % 2000 == 0:
                print(f"  Processed {n_firms:,} firms ...")

    if not result_dfs:
        print("ERROR: No firms with sufficient data for PIM")
        return

    pim_df = pd.concat(result_dfs)
    print(f"  PIM computed for {n_firms:,} firms, {len(pim_df):,} firm-years")

    # Merge back
    df = df.merge(
        pim_df[["cik", "fiscal_year", "capital_stock_pi", "firm_delta"]],
        on=["cik", "fiscal_year"], how="left", suffixes=("", "_new")
    )

    # Handle potential duplicate columns
    for col in ["capital_stock_pi", "firm_delta"]:
        if f"{col}_new" in df.columns:
            df[col] = df[f"{col}_new"]
            df.drop(columns=[f"{col}_new"], inplace=True)

    # Replacement cost adjustment
    if REPLACEMENT_PATH.exists():
        print("\nApplying replacement cost adjustment ...")
        rc = pd.read_csv(REPLACEMENT_PATH)
        # Use aggregate ratio (uniform across sectors for now)
        rc_agg = rc.drop_duplicates("year")[["year", "replacement_ratio"]]
        rc_agg.columns = ["fiscal_year", "replacement_ratio"]
        df = df.merge(rc_agg, on="fiscal_year", how="left")
        df["capital_stock_rc"] = df["capital_stock_pi"] * df["replacement_ratio"].fillna(1.0)
        df.drop(columns=["replacement_ratio"], inplace=True)
        print(f"  Replacement cost adjustment applied")
    elif BEA_FA_PATH.exists():
        bea = pd.read_parquet(BEA_FA_PATH)
        if "replacement_ratio" in bea.columns:
            bea_merge = bea[["year", "replacement_ratio"]].rename(columns={"year": "fiscal_year"})
            df = df.merge(bea_merge, on="fiscal_year", how="left")
            df["capital_stock_rc"] = df["capital_stock_pi"] * df["replacement_ratio"].fillna(1.0)
            df.drop(columns=["replacement_ratio"], inplace=True)
        else:
            df["capital_stock_rc"] = df["capital_stock_pi"]
    else:
        print("  No BEA fixed asset data — using historical cost only")
        df["capital_stock_rc"] = df["capital_stock_pi"]

    # Derived columns
    print("\nComputing derived columns ...")

    # Proper Tobin's Q
    shares = df["shares_out_bs"].fillna(df.get("shares_outstanding", np.nan))
    mkt_cap = df.get("close_price", pd.Series(dtype=float)) * shares
    valid_q = mkt_cap.notna() & (df["capital_stock_rc"] > 0)
    df["tobins_q_proper"] = np.where(valid_q, mkt_cap / df["capital_stock_rc"], np.nan)
    n_q = valid_q.sum()
    print(f"  tobins_q_proper: {n_q:,} values")

    # Organic composition (C/V)
    valid_cv = (df["capital_stock_pi"] > 0) & (df["sga_expense"].notna()) & (df["sga_expense"] > 0)
    df["organic_comp_pi"] = np.where(valid_cv, df["capital_stock_pi"] / df["sga_expense"], np.nan)
    n_cv = valid_cv.sum()
    print(f"  organic_comp_pi: {n_cv:,} values")

    # Profit rate on PIM capital
    valid_r = (df["capital_stock_pi"] > 0) & df["operating_income"].notna()
    df["profit_rate_pi"] = np.where(valid_r, df["operating_income"] / df["capital_stock_pi"], np.nan)
    n_r = valid_r.sum()
    print(f"  profit_rate_pi: {n_r:,} values")

    # Save
    df.to_parquet(CLEAN_PATH, index=False)
    print(f"\nSaved: {CLEAN_PATH} ({len(df.columns)} columns)")

    # Save log
    log = pim_df.groupby("cik").agg(
        n_years=("fiscal_year", "count"),
        mean_delta=("firm_delta", "mean"),
        final_k=("capital_stock_pi", "last"),
    ).reset_index()
    log.to_csv(DATA_DIR / "capital_stock_log.csv", index=False)
    print(f"Saved: capital_stock_log.csv ({len(log):,} firms)")

    # Summary stats
    print(f"\n=== PIM Summary ===")
    valid = df["capital_stock_pi"].notna() & (df["capital_stock_pi"] > 0)
    print(f"  Coverage: {valid.sum():,} / {len(df):,} ({valid.sum()/len(df)*100:.1f}%)")
    if valid.sum() > 0:
        print(f"  Median K (PIM): ${df.loc[valid, 'capital_stock_pi'].median()/1e6:.0f}M")
        if "organic_comp_pi" in df.columns:
            oc = df["organic_comp_pi"].dropna()
            print(f"  Median C/V: {oc.median():.2f}")
        if "profit_rate_pi" in df.columns:
            pr = df["profit_rate_pi"].dropna()
            print(f"  Median r (PIM): {pr.median():.4f}")


if __name__ == "__main__":
    run()
