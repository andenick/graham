#!/usr/bin/env python3
"""D14: Interest Rate Transmission — how fed funds flows to corporate behavior."""
from pathlib import Path
import numpy as np, pandas as pd

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base.parquet"

def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    df = df.dropna(subset=["total_assets"])
    df = df[df["total_assets"] > 0]
    agg = df.groupby("fiscal_year").agg(
        fed_funds=("fed_funds_rate", "first"),
        ie_ta=("interest_expense", lambda x: x.sum() / df.loc[x.index, "total_assets"].sum()),
        debt_ta=("long_term_debt", lambda x: x.sum() / df.loc[x.index, "total_assets"].sum()),
        cash_ta=("cash_and_equivalents", lambda x: x.sum() / df.loc[x.index, "total_assets"].sum()),
        capex_ta=("capital_expenditures", lambda x: x.abs().sum() / df.loc[x.index, "total_assets"].sum()),
    ).dropna(subset=["fed_funds"])
    # Compute year-over-year changes
    changes = agg.diff().dropna()
    changes.columns = [f"d_{c}" for c in changes.columns]
    combined = pd.concat([agg, changes], axis=1).dropna(subset=["d_fed_funds"])
    out = DATA_DIR / "D14_rate_transmission.csv"
    combined.reset_index().to_csv(out, index=False)
    print(f"Saved: {out} ({len(combined)} years)")
    corr_cols = ["d_fed_funds", "d_ie_ta", "d_debt_ta", "d_cash_ta", "d_capex_ta"]
    available = [c for c in corr_cols if c in combined.columns]
    if len(available) >= 3:
        corr = combined[available].corr()
        out2 = DATA_DIR / "D14_correlation_matrix.csv"
        corr.to_csv(out2)
        print(f"Saved: {out2}")
        print(f"\n--- D14: Rate Transmission ---")
        print(f"  Correlations with Δfed_funds:")
        for c in available[1:]:
            print(f"    {c:20s} {corr.loc['d_fed_funds', c]:+.3f}")

if __name__ == "__main__": run()
