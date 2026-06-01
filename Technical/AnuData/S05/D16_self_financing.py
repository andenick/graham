#!/usr/bin/env python3
"""D16: Self-Financing Ratio (Kalecki/Steindl) — can firms fund investment internally?"""
from pathlib import Path
import numpy as np, pandas as pd

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base.parquet"

def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    df = df.dropna(subset=["operating_cash_flow", "capital_expenditures"])
    df = df[df["capital_expenditures"].abs() > 0]
    df["sfr"] = df["operating_cash_flow"] / df["capital_expenditures"].abs()
    results = []
    for (sector, year), grp in df.groupby(["sector", "fiscal_year"]):
        if len(grp) < 5: continue
        ocf = grp["operating_cash_flow"].sum()
        capex = grp["capital_expenditures"].abs().sum()
        results.append({"sector": sector, "fiscal_year": year, "n_firms": len(grp),
                        "agg_sfr": ocf / capex if capex > 0 else np.nan,
                        "median_sfr": grp["sfr"].median(),
                        "pct_self_financing": (grp["sfr"] >= 1).mean()})
    result = pd.DataFrame(results)
    out = DATA_DIR / "D16_self_financing.csv"
    result.to_csv(out, index=False)
    print(f"Saved: {out} ({len(result):,} rows)")
    print(f"\n--- D16: Self-Financing ---")
    agg = result.groupby("fiscal_year").agg(sfr=("agg_sfr", "mean"), pct=("pct_self_financing", "mean"))
    for s, e in [(2000, 2009), (2010, 2019), (2020, 2025)]:
        dec = agg.loc[s:e]
        if not dec.empty:
            print(f"  {s}-{e}: SFR={dec['sfr'].mean():.2f}, %self-financing={dec['pct'].mean():.1%}")

if __name__ == "__main__": run()
