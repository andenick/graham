#!/usr/bin/env python3
"""D19: Financial Fragility Index — composite Minsky-inspired measure."""
from pathlib import Path
import numpy as np, pandas as pd

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base.parquet"

def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    df = df.dropna(subset=["total_assets", "total_liabilities"])
    df = df[df["total_assets"] > 0]
    # Components (higher = more fragile)
    df["c_leverage"] = (df["total_liabilities"] / df["total_assets"]).clip(0, 1)
    has_icr = df["operating_income"].notna() & df["interest_expense"].notna() & (df["interest_expense"] > 0)
    df.loc[has_icr, "c_icr_weak"] = 1 / (1 + (df.loc[has_icr, "operating_income"] / df.loc[has_icr, "interest_expense"]).clip(0, 10))
    has_cash = df["cash_and_equivalents"].notna() & df["current_liabilities"].notna() & (df["current_liabilities"] > 0)
    df.loc[has_cash, "c_cash_inad"] = (1 - (df.loc[has_cash, "cash_and_equivalents"] / df.loc[has_cash, "current_liabilities"]).clip(0, 1))
    has_mat = df["current_liabilities"].notna() & (df["total_liabilities"] > 0)
    df.loc[has_mat, "c_short_debt"] = df.loc[has_mat, "current_liabilities"] / df.loc[has_mat, "total_liabilities"]
    components = ["c_leverage", "c_icr_weak", "c_cash_inad", "c_short_debt"]
    df["fragility"] = df[components].mean(axis=1)
    results = []
    for year, grp in df.groupby("fiscal_year"):
        valid = grp["fragility"].dropna()
        if len(valid) < 50: continue
        ta = grp[grp["fragility"].notna()]
        wt_frag = (ta["fragility"] * ta["total_assets"]).sum() / ta["total_assets"].sum()
        row = {"fiscal_year": year, "n_firms": len(valid),
               "fragility_asset_wt": wt_frag, "fragility_median": valid.median(),
               "fragility_p75": valid.quantile(0.75), "fragility_p90": valid.quantile(0.90),
               "pct_high_fragility": (valid > 0.6).mean()}
        if "fed_funds_rate" in grp.columns:
            row["fed_funds"] = grp["fed_funds_rate"].iloc[0]
        results.append(row)
    result = pd.DataFrame(results)
    out = DATA_DIR / "D19_fragility_index.csv"
    result.to_csv(out, index=False)
    print(f"Saved: {out} ({len(result)} years)")
    print(f"\n--- D19: Fragility Index ---")
    for s, e in [(2005, 2007), (2008, 2009), (2010, 2019), (2020, 2025)]:
        dec = result[(result["fiscal_year"] >= s) & (result["fiscal_year"] <= e)]
        if not dec.empty:
            label = "GFC" if s == 2008 else f"{s}-{e}"
            print(f"  {label}: Fragility={dec['fragility_asset_wt'].mean():.3f}, "
                  f"High-fragility={dec['pct_high_fragility'].mean():.1%}")

if __name__ == "__main__": run()
