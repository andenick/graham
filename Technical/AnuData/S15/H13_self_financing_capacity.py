#!/usr/bin/env python3
"""
H13: Retained Earnings & External Funding Dependence.

Tests whether negative retained earnings create a fragility trap:
negative RE → higher WACC → lower investment → worse earnings → more negative RE.
"""

from pathlib import Path
import numpy as np, pandas as pd

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base.parquet"
WACC_FILE = Path(__file__).parent.parent / "S10" / "data" / "F04_firm_wacc.csv"
MIN_YEAR = 2008

def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    df = df[(df["fiscal_year"] >= MIN_YEAR) & (df["sector"] != "Unknown")].copy()
    df = df.dropna(subset=["retained_earnings", "total_assets"])
    df = df[df["total_assets"] > 0]
    print(f"Loaded {len(df):,} records")

    df["re_ta"] = df["retained_earnings"] / df["total_assets"]
    df["re_positive"] = (df["retained_earnings"] > 0).astype(int)

    # Merge WACC
    if WACC_FILE.exists():
        wacc = pd.read_csv(WACC_FILE, dtype={"cik": str}, usecols=["cik","fiscal_year","wacc"])
        df["cik"] = df["cik"].astype(str)
        df = df.merge(wacc, on=["cik","fiscal_year"], how="left")

    # Annual summary
    results = []
    for year, grp in df.groupby("fiscal_year"):
        neg = grp[grp["retained_earnings"] < 0]
        pos = grp[grp["retained_earnings"] > 0]
        r = {"fiscal_year": year, "n_firms": len(grp),
             "pct_negative_re": (grp["retained_earnings"] < 0).mean(),
             "median_re_ta": grp["re_ta"].median()}
        if "wacc" in grp.columns:
            r["wacc_neg_re"] = neg["wacc"].median() if len(neg) > 10 else np.nan
            r["wacc_pos_re"] = pos["wacc"].median() if len(pos) > 10 else np.nan
            r["wacc_gap"] = r.get("wacc_neg_re", np.nan) - r.get("wacc_pos_re", np.nan) if pd.notna(r.get("wacc_neg_re")) and pd.notna(r.get("wacc_pos_re")) else np.nan
        r["roa_neg_re"] = neg["roa"].median() if len(neg) > 10 else np.nan
        r["roa_pos_re"] = pos["roa"].median() if len(pos) > 10 else np.nan
        results.append(r)

    out = pd.DataFrame(results)
    path = DATA_DIR / "H13_self_financing.csv"
    out.to_csv(path, index=False)
    print(f"Saved: {path} ({len(out):,} rows)")

    print(f"\n--- Self-Financing Capacity ---")
    for _, row in out.iterrows():
        wacc_g = f"WACC gap={row.get('wacc_gap',np.nan):+.1%}" if pd.notna(row.get("wacc_gap")) else ""
        print(f"  {int(row['fiscal_year'])}: NegRE={row['pct_negative_re']:.0%}  "
              f"ROA(neg)={row['roa_neg_re']:.3f}  ROA(pos)={row['roa_pos_re']:.3f}  {wacc_g}")

if __name__ == "__main__":
    run()
