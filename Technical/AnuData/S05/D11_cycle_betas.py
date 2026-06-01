#!/usr/bin/env python3
"""D11: Business Cycle Betas — sectoral cyclicality."""
from pathlib import Path
import numpy as np, pandas as pd

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base.parquet"

def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    df = df[df["sector"] != "Unknown"]
    df = df.dropna(subset=["operating_income", "total_assets"])
    df = df[df["total_assets"] > 0]
    sector_yr = df.groupby(["sector", "fiscal_year"]).agg(oi=("operating_income", "sum"), ta=("total_assets", "sum")).reset_index()
    sector_yr["r"] = sector_yr["oi"] / sector_yr["ta"]
    agg = df.groupby("fiscal_year").agg(oi=("operating_income", "sum"), ta=("total_assets", "sum")).reset_index()
    agg["r_agg"] = agg["oi"] / agg["ta"]
    sector_yr = sector_yr.merge(agg[["fiscal_year", "r_agg"]], on="fiscal_year")
    results = []
    for sector, grp in sector_yr.groupby("sector"):
        if len(grp) < 8: continue
        cov = np.cov(grp["r"].values, grp["r_agg"].values)
        var_agg = cov[1, 1]
        beta = cov[0, 1] / var_agg if var_agg > 0 else np.nan
        results.append({"sector": sector, "profit_beta": beta, "avg_rate": grp["r"].mean(),
                        "std_rate": grp["r"].std(), "n_years": len(grp),
                        "classification": "cyclical" if beta > 1.2 else "defensive" if beta < 0.8 else "neutral"})
    result = pd.DataFrame(results).sort_values("profit_beta", ascending=False)
    out = DATA_DIR / "D11_cycle_betas.csv"
    result.to_csv(out, index=False)
    print(f"Saved: {out}")
    print(f"\n--- D11: Business Cycle Betas ---")
    for _, row in result.iterrows():
        print(f"  {row['sector']:30s} β={row['profit_beta']:+.2f} ({row['classification']}), avg r={row['avg_rate']:.4f}")

if __name__ == "__main__": run()
