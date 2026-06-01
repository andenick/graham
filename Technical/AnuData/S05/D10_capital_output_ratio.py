#!/usr/bin/env python3
"""D10: Capital-Output Ratio — is capital becoming more or less productive?"""
from pathlib import Path
import numpy as np, pandas as pd

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base.parquet"

def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    df = df.dropna(subset=["total_assets", "revenue"])
    df = df[(df["total_assets"] > 0) & (df["revenue"] > 0)]
    results = []
    for year, grp in df.groupby("fiscal_year"):
        if len(grp) < 50: continue
        ta = grp["total_assets"].sum()
        rev = grp["revenue"].sum()
        row = {"fiscal_year": year, "n_firms": grp["cik"].nunique(),
               "ky_total": ta / rev}
        if "ppe_net" in grp.columns and grp["ppe_net"].notna().any():
            ppe = grp["ppe_net"].sum()
            row["ky_ppe"] = ppe / rev
        if grp["net_income"].notna().any():
            ni = grp["net_income"].sum()
            row["profit_share"] = ni / rev
            row["profit_rate_implied"] = ni / ta  # r = π/Y × Y/K = profit_share / K/Y
        if "deflator_ratio" in grp.columns and grp["deflator_ratio"].notna().any():
            d = grp["deflator_ratio"].iloc[0]
            row["ky_total_real"] = (ta / d) / (rev / d)  # cancels, but keeps for clarity
        results.append(row)
    result = pd.DataFrame(results)
    out = DATA_DIR / "D10_capital_output.csv"
    result.to_csv(out, index=False)
    print(f"Saved: {out} ({len(result)} years)")
    print(f"\n--- D10: Capital-Output Ratio ---")
    for s, e in [(2000, 2009), (2010, 2019), (2020, 2025)]:
        dec = result[(result["fiscal_year"] >= s) & (result["fiscal_year"] <= e)]
        if not dec.empty:
            print(f"  {s}-{e}: K/Y={dec['ky_total'].mean():.2f}, "
                  f"PPE/Y={dec.get('ky_ppe', pd.Series()).mean():.2f}, "
                  f"r=π/K={dec.get('profit_rate_implied', pd.Series()).mean():.4f}")

if __name__ == "__main__": run()
