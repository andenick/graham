#!/usr/bin/env python3
"""D12: Crisis Recovery Asymmetry — do big firms recover faster?"""
from pathlib import Path
import numpy as np, pandas as pd

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base.parquet"

def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    df = df.dropna(subset=["revenue", "total_assets"])
    df = df[df["revenue"] > 0]
    crises = [("GFC", 2008, 2009), ("COVID", 2019, 2020)]
    results = []
    for crisis_name, pre_year, trough_year in crises:
        pre = df[df["fiscal_year"] == pre_year].copy()
        if len(pre) < 100: continue
        pre["size_q"] = pd.qcut(pre["total_assets"].rank(method="first"), 4, labels=["Q1_small", "Q2", "Q3", "Q4_large"])
        cik_size = pre.set_index("cik")["size_q"].to_dict()
        pre_rev = pre.set_index("cik")["revenue"].to_dict()
        for offset in range(0, 6):
            yr = trough_year + offset
            yr_data = df[df["fiscal_year"] == yr]
            for q in ["Q1_small", "Q2", "Q3", "Q4_large"]:
                q_ciks = [c for c, s in cik_size.items() if s == q]
                q_data = yr_data[yr_data["cik"].isin(q_ciks)]
                if len(q_data) < 10: continue
                recovery_ratios = []
                for cik in q_data["cik"]:
                    if cik in pre_rev and pre_rev[cik] > 0:
                        curr_rev = q_data[q_data["cik"] == cik]["revenue"].iloc[0]
                        recovery_ratios.append(curr_rev / pre_rev[cik])
                if recovery_ratios:
                    results.append({"crisis": crisis_name, "years_after": offset,
                                    "size_quartile": q, "n_firms": len(recovery_ratios),
                                    "median_recovery": np.median(recovery_ratios),
                                    "mean_recovery": np.mean(recovery_ratios)})
    result = pd.DataFrame(results)
    out = DATA_DIR / "D12_crisis_recovery.csv"
    result.to_csv(out, index=False)
    print(f"Saved: {out} ({len(result)} rows)")
    print(f"\n--- D12: Crisis Recovery ---")
    for crisis in result["crisis"].unique():
        print(f"  {crisis} (revenue recovery at t+3):")
        sub = result[(result["crisis"] == crisis) & (result["years_after"] == 3)]
        for _, row in sub.iterrows():
            print(f"    {row['size_quartile']}: {row['median_recovery']:.2f}x pre-crisis")

if __name__ == "__main__": run()
