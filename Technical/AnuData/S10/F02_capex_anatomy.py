#!/usr/bin/env python3
"""
F02: Capital Expenditure Decomposition.

Separates maintenance capex (depreciation replacement) from growth capex
(net new investment). Shows what fraction of cash flow is reinvested.
"""

from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base.parquet"
MIN_YEAR = 2008


def compute_firm_capex(df: pd.DataFrame) -> pd.DataFrame:
    df = df[df["fiscal_year"] >= MIN_YEAR].copy()
    df = df.dropna(subset=["capital_expenditures"])
    df = df[df["capital_expenditures"] != 0]

    capex = df["capital_expenditures"].abs()
    dep = df["depreciation_amortization"].fillna(0).abs()

    df["maintenance_capex"] = dep.clip(upper=capex)
    df["growth_capex"] = (capex - dep).clip(lower=0)
    df["replacement_ratio"] = capex / dep.where(dep > 0)
    df["capex_intensity"] = capex / df["revenue"].where(df["revenue"] > 0)
    df["capex_to_ocf"] = capex / df["operating_cash_flow"].where(df["operating_cash_flow"] > 0)
    df["investment_rate"] = capex / df["total_assets"].where(df["total_assets"] > 0)
    df["growth_capex_share"] = df["growth_capex"] / capex.where(capex > 0)

    ocf = df["operating_cash_flow"].fillna(0)
    df["capex_debt_funded"] = ((capex - ocf).clip(lower=0) / capex).where(capex > 0)

    # Buyback intensity for comparison
    df["buyback_intensity"] = (
        df["buyback_amount"].fillna(0) / df["revenue"].where(df["revenue"] > 0)
    )

    for col in ["replacement_ratio", "capex_intensity", "capex_to_ocf", "investment_rate"]:
        lo, hi = df[col].quantile(0.01), df[col].quantile(0.99)
        df[col] = df[col].clip(lo, hi)

    return df


def aggregate(firm: pd.DataFrame) -> pd.DataFrame:
    firm = firm[firm["sector"] != "Unknown"]

    agg = firm.groupby(["sector", "fiscal_year"]).agg(
        total_capex_bn=("capital_expenditures", lambda x: x.abs().sum() / 1e9),
        total_maintenance_bn=("maintenance_capex", lambda x: x.sum() / 1e9),
        total_growth_bn=("growth_capex", lambda x: x.sum() / 1e9),
        replacement_ratio=("replacement_ratio", "median"),
        capex_intensity=("capex_intensity", "median"),
        capex_to_ocf=("capex_to_ocf", "median"),
        growth_capex_share=("growth_capex_share", "median"),
        capex_debt_funded=("capex_debt_funded", "median"),
        buyback_intensity=("buyback_intensity", "median"),
        n_firms=("cik", "nunique"),
    ).reset_index()

    return agg


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    print(f"Loaded {len(df):,} records")

    firm = compute_firm_capex(df)

    out_cols = ["cik", "fiscal_year", "sector", "capital_expenditures",
                "maintenance_capex", "growth_capex", "replacement_ratio",
                "capex_intensity", "capex_to_ocf", "investment_rate",
                "growth_capex_share", "capex_debt_funded", "buyback_intensity"]
    p1 = DATA_DIR / "F02_firm_capex.csv"
    firm[out_cols].to_csv(p1, index=False)
    print(f"Saved: {p1} ({len(firm):,} rows)")

    agg = aggregate(firm)
    p2 = DATA_DIR / "F02_capex_anatomy.csv"
    agg.to_csv(p2, index=False)
    print(f"Saved: {p2} ({len(agg):,} rows)")

    recent = agg[agg["fiscal_year"] >= 2020]
    if not recent.empty:
        print(f"\n--- CapEx Anatomy (2020+) ---")
        summary = recent.groupby("sector").agg(
            rr=("replacement_ratio", "median"),
            gs=("growth_capex_share", "median"),
            ci=("capex_intensity", "median"),
            bi=("buyback_intensity", "median"),
        ).sort_values("gs", ascending=False)
        for sector, row in summary.iterrows():
            print(f"  {sector:30s}  RR={row['rr']:.2f}  Growth%={row['gs']:.0%}  "
                  f"CapEx/Rev={row['ci']:.1%}  Buyback/Rev={row['bi']:.1%}")


if __name__ == "__main__":
    run()
