#!/usr/bin/env python3
"""D15: Accumulation Regime Classification — profit-led, wage-led, finance-led."""
from pathlib import Path
import numpy as np, pandas as pd

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base.parquet"

def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    df = df.dropna(subset=["revenue", "total_assets"])
    df = df[(df["revenue"] > 0) & (df["total_assets"] > 0)]
    agg = []
    for year, grp in df.groupby("fiscal_year"):
        rev = grp["revenue"].sum()
        ta = grp["total_assets"].sum()
        row = {"fiscal_year": year}
        row["profit_share"] = grp["net_income"].sum() / rev if grp["net_income"].notna().any() else np.nan
        row["investment_rate"] = grp["capital_expenditures"].abs().sum() / ta if grp["capital_expenditures"].notna().any() else np.nan
        row["leverage"] = grp["long_term_debt"].sum() / grp["stockholders_equity"].sum() if grp["stockholders_equity"].notna().any() and grp["stockholders_equity"].sum() > 0 else np.nan
        row["buyback_intensity"] = grp["buyback_amount"].sum() / rev if "buyback_amount" in grp.columns and grp["buyback_amount"].notna().any() else np.nan
        agg.append(row)
    result = pd.DataFrame(agg)
    # Classify regime
    result["d_profit"] = result["profit_share"].diff()
    result["d_invest"] = result["investment_rate"].diff()
    result["d_leverage"] = result["leverage"].diff()
    def classify(row):
        if pd.isna(row.get("d_profit")): return "unknown"
        if row.get("d_profit", 0) > 0.005 and row.get("d_invest", 0) > 0.002: return "profit-led accumulation"
        if row.get("d_leverage", 0) > 0.05: return "finance-led"
        if row.get("buyback_intensity", 0) > 0.03 and row.get("d_invest", 0) < 0: return "rentier"
        if row.get("d_profit", 0) < -0.005: return "squeeze"
        return "neutral"
    result["regime"] = result.apply(classify, axis=1)
    out = DATA_DIR / "D15_accumulation_regimes.csv"
    result.to_csv(out, index=False)
    print(f"Saved: {out} ({len(result)} years)")
    print(f"\n--- D15: Accumulation Regimes ---")
    print(result[["fiscal_year", "profit_share", "investment_rate", "leverage", "buyback_intensity", "regime"]].tail(10).to_string(index=False))

if __name__ == "__main__": run()
