#!/usr/bin/env python3
"""
H16: Profit Persistence × Concentration.

Tests whether oligopoly (high CR4) makes profit positions stickier.
"""

from pathlib import Path
import numpy as np, pandas as pd

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base.parquet"
CR4_FILE = Path(__file__).parent.parent / "S04" / "data" / "C01_concentration.csv"
MIN_YEAR = 2008

def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    df = df[(df["fiscal_year"] >= MIN_YEAR) & (df["sector"] != "Unknown")].copy()
    df = df.dropna(subset=["roa"])
    print(f"Loaded {len(df):,} records")

    cr4 = pd.read_csv(CR4_FILE)
    sector_cr4 = cr4.groupby("sector")["cr4"].median().reset_index()
    median_cr4 = sector_cr4["cr4"].median()
    sector_cr4["concentrated"] = sector_cr4["cr4"] > median_cr4

    df = df.merge(sector_cr4[["sector","concentrated"]], on="sector", how="left")
    df = df.dropna(subset=["concentrated"])

    df["roa_q"] = df.groupby("fiscal_year")["roa"].transform(
        lambda x: pd.qcut(x, 4, labels=["Q1","Q2","Q3","Q4"], duplicates="drop"))
    df = df.dropna(subset=["roa_q"])
    df = df.sort_values(["cik","fiscal_year"])
    df["next_q"] = df.groupby("cik")["roa_q"].shift(-1)
    df["next_yr"] = df.groupby("cik")["fiscal_year"].shift(-1)
    trans = df.dropna(subset=["next_q"])
    trans = trans[trans["next_yr"] == trans["fiscal_year"] + 1]

    results = []
    for conc_label, conc_val in [("Concentrated", True), ("Competitive", False)]:
        sub = trans[trans["concentrated"] == conc_val]
        if len(sub) < 100:
            continue
        matrix = pd.crosstab(sub["roa_q"], sub["next_q"], normalize="index")
        for from_q in matrix.index:
            for to_q in matrix.columns:
                results.append({"market_type": conc_label, "from": str(from_q), "to": str(to_q),
                                "probability": round(matrix.loc[from_q, to_q], 4),
                                "n": int(len(sub[(sub["roa_q"]==from_q)&(sub["next_q"]==to_q)]))})

    out = pd.DataFrame(results)
    path = DATA_DIR / "H16_competition_persistence.csv"
    out.to_csv(path, index=False)
    print(f"Saved: {path} ({len(out):,} rows)")

    # Key comparison: Q4 persistence
    print(f"\n--- Profit Persistence: Concentrated vs Competitive ---")
    for mt in ["Concentrated", "Competitive"]:
        sub = out[(out["market_type"]==mt)&(out["from"]==out["to"])]
        if not sub.empty:
            print(f"\n  {mt} sectors:")
            for _, row in sub.iterrows():
                print(f"    {row['from']:5s} stays: {row['probability']:.1%}")

    conc_q4 = out[(out["market_type"]=="Concentrated")&(out["from"]=="Q4")&(out["to"]=="Q4")]
    comp_q4 = out[(out["market_type"]=="Competitive")&(out["from"]=="Q4")&(out["to"]=="Q4")]
    if not conc_q4.empty and not comp_q4.empty:
        gap = conc_q4.iloc[0]["probability"] - comp_q4.iloc[0]["probability"]
        print(f"\n  Q4 persistence gap: {gap:+.1%} ({'oligopoly protects profit' if gap > 0 else 'competition effect'})")

if __name__ == "__main__":
    run()
