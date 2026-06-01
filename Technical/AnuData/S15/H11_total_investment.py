#!/usr/bin/env python3
"""
H11: Total Investment = CapEx + R&D.

Tests whether the "investment drought" is real or just a shift from
tangible (capex) to intangible (R&D) capital.
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base.parquet"
MIN_YEAR = 2008


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    df = df[(df["fiscal_year"] >= MIN_YEAR) & (df["sector"] != "Unknown")].copy()
    print(f"Loaded {len(df):,} records")

    capex = df["capital_expenditures"].fillna(0).abs()
    rd = df["rd_expense"].fillna(0).abs()
    dep = df["depreciation_amortization"].fillna(0).abs()
    amort = df["amortization_intangibles"].fillna(0).abs()

    df["total_investment"] = capex + rd
    df["tangible_rate"] = capex / df["revenue"].where(df["revenue"] > 0)
    df["intangible_rate"] = rd / df["revenue"].where(df["revenue"] > 0)
    df["total_inv_rate"] = df["total_investment"] / df["revenue"].where(df["revenue"] > 0)
    df["intangible_share"] = rd / df["total_investment"].where(df["total_investment"] > 0)
    df["total_replacement"] = df["total_investment"] / (dep + amort).where((dep + amort) > 0)
    df["capex_only_replacement"] = capex / dep.where(dep > 0)

    for col in ["tangible_rate", "intangible_rate", "total_inv_rate", "total_replacement", "capex_only_replacement"]:
        lo, hi = df[col].quantile(0.01), df[col].quantile(0.99)
        df[col] = df[col].clip(lo, hi)

    # Firm output
    out = df[["cik", "fiscal_year", "sector", "total_investment", "tangible_rate",
              "intangible_rate", "total_inv_rate", "intangible_share",
              "total_replacement", "capex_only_replacement"]].dropna(subset=["total_inv_rate"])
    p1 = DATA_DIR / "H11_firm_investment.csv"
    out.to_csv(p1, index=False)
    print(f"Saved: {p1} ({len(out):,} rows)")

    # Sector aggregation
    agg = df.groupby(["sector", "fiscal_year"]).agg(
        tangible_rate=("tangible_rate", "median"),
        intangible_rate=("intangible_rate", "median"),
        total_inv_rate=("total_inv_rate", "median"),
        intangible_share=("intangible_share", "median"),
        total_replacement=("total_replacement", "median"),
        capex_only_replacement=("capex_only_replacement", "median"),
        total_capex_bn=("capital_expenditures", lambda x: x.abs().sum() / 1e9),
        total_rd_bn=("rd_expense", lambda x: x.fillna(0).abs().sum() / 1e9),
        n_firms=("cik", "nunique"),
    ).reset_index()

    p2 = DATA_DIR / "H11_total_investment.csv"
    agg.to_csv(p2, index=False)
    print(f"Saved: {p2} ({len(agg):,} rows)")

    # The key question
    recent = agg[agg["fiscal_year"] >= 2020]
    early = agg[(agg["fiscal_year"] >= 2010) & (agg["fiscal_year"] <= 2014)]
    if not recent.empty and not early.empty:
        r_total = recent["total_inv_rate"].median()
        e_total = early["total_inv_rate"].median()
        r_capex = recent["tangible_rate"].median()
        e_capex = early["tangible_rate"].median()
        r_rd = recent["intangible_rate"].median()
        e_rd = early["intangible_rate"].median()

        print(f"\n--- Is the Investment Drought Real? ---")
        print(f"  CapEx/Revenue:        {e_capex:.1%} (2010-14) → {r_capex:.1%} (2020+)  Δ={r_capex-e_capex:+.1%}")
        print(f"  R&D/Revenue:          {e_rd:.1%} (2010-14) → {r_rd:.1%} (2020+)  Δ={r_rd-e_rd:+.1%}")
        print(f"  Total Inv/Revenue:    {e_total:.1%} (2010-14) → {r_total:.1%} (2020+)  Δ={r_total-e_total:+.1%}")

        if r_total < e_total:
            print(f"  VERDICT: Drought is REAL even with R&D included ({(e_total-r_total)/e_total:.0%} decline)")
        elif r_capex < e_capex and r_total >= e_total:
            print(f"  VERDICT: Drought is a TRANSFORMATION — tangible fell but R&D compensated")
        else:
            print(f"  VERDICT: No drought — total investment rate stable or rising")

    print(f"\n--- Sector Intangible Share (2020+) ---")
    summary = recent.groupby("sector")["intangible_share"].median().sort_values(ascending=False)
    for sector, share in summary.items():
        print(f"  {sector:30s}  R&D share={share:.0%}")


if __name__ == "__main__":
    run()
