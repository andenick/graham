#!/usr/bin/env python3
"""D09: Micro Profit Share — aggregate profits/revenue from firm-level data."""
from pathlib import Path
import numpy as np, pandas as pd

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base.parquet"

def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    df = df.dropna(subset=["revenue"])
    df = df[df["revenue"] > 0]
    results = []
    for year, grp in df.groupby("fiscal_year"):
        rev = grp["revenue"].sum()
        row = {"fiscal_year": year, "n_firms": grp["cik"].nunique(), "total_revenue_tn": rev / 1e12}
        if grp["net_income"].notna().any():
            row["net_profit_share"] = grp["net_income"].sum() / rev
        if grp["operating_income"].notna().any():
            row["operating_profit_share"] = grp["operating_income"].sum() / rev
        if grp["gross_profit"].notna().any():
            row["gross_profit_share"] = grp["gross_profit"].sum() / rev
        if "bea_corporate_profits_bn" in grp.columns and grp["bea_corporate_profits_bn"].notna().any():
            row["bea_profits_bn"] = grp["bea_corporate_profits_bn"].iloc[0]
        if "gdp_deflator" in grp.columns and grp["gdp_deflator"].notna().any():
            row["deflator"] = grp["gdp_deflator"].iloc[0]
        results.append(row)
    result = pd.DataFrame(results)
    out = DATA_DIR / "D09_micro_profit_share.csv"
    result.to_csv(out, index=False)
    print(f"Saved: {out} ({len(result)} years)")
    print(f"\n--- D09: Micro Profit Share ---")
    for s, e in [(2000, 2009), (2010, 2019), (2020, 2025)]:
        dec = result[(result["fiscal_year"] >= s) & (result["fiscal_year"] <= e)]
        if not dec.empty:
            print(f"  {s}-{e}: Net share={dec['net_profit_share'].mean():.3f}, "
                  f"Operating share={dec.get('operating_profit_share', pd.Series()).mean():.3f}")

if __name__ == "__main__": run()
