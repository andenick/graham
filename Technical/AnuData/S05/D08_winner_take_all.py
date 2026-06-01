#!/usr/bin/env python3
"""D08: Winner-Take-All Dynamics — P90/P50 divergence across metrics."""
from pathlib import Path
import numpy as np, pandas as pd

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base.parquet"

def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    results = []
    for year, grp in df.groupby("fiscal_year"):
        for metric in ["revenue", "net_income", "total_assets", "operating_income"]:
            vals = grp[metric].dropna()
            vals = vals[vals > 0]
            if len(vals) < 100: continue
            p50 = vals.median()
            if p50 <= 0: continue
            top10 = vals.nlargest(max(1, len(vals) // 10))
            mid50 = vals[(vals >= vals.quantile(0.25)) & (vals <= vals.quantile(0.75))]
            results.append({"fiscal_year": year, "metric": metric, "n": len(vals),
                            "p90_p50": vals.quantile(0.90) / p50,
                            "p99_p50": vals.quantile(0.99) / p50,
                            "p99_p90": vals.quantile(0.99) / vals.quantile(0.90) if vals.quantile(0.90) > 0 else np.nan,
                            "pull_away": top10.mean() / mid50.mean() if mid50.mean() > 0 else np.nan})
    result = pd.DataFrame(results)
    out = DATA_DIR / "D08_winner_take_all.csv"
    result.to_csv(out, index=False)
    print(f"Saved: {out} ({len(result)} rows)")
    print(f"\n--- D08: Winner-Take-All ---")
    for metric in ["revenue", "net_income"]:
        sub = result[result["metric"] == metric]
        early = sub[(sub["fiscal_year"] >= 2005) & (sub["fiscal_year"] < 2010)]
        late = sub[sub["fiscal_year"] >= 2020]
        if not early.empty and not late.empty:
            print(f"  {metric}: P99/P50 {early['p99_p50'].mean():.0f} → {late['p99_p50'].mean():.0f}, "
                  f"Pull-away {early['pull_away'].mean():.0f} → {late['pull_away'].mean():.0f}")

if __name__ == "__main__": run()
