#!/usr/bin/env python3
"""
T01: Kalecki's Profit Equation — Profits = Investment + Capitalist Consumption.

Tests whether aggregate panel profits equal investment + distributions,
and tracks which component drives profit variation over time.
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base.parquet"
NIPA_FILE = Path(__file__).parent.parent / "S18" / "data" / "M07_nipa_reference.parquet"
MIN_YEAR = 2008


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    df = df[df["fiscal_year"] >= MIN_YEAR].copy()
    print(f"Loaded {len(df):,} records")

    shares = df["shares_out_bs"].fillna(df["shares_outstanding"])

    results = []
    for year, grp in df.groupby("fiscal_year"):
        capex = grp["capital_expenditures"].fillna(0).abs().sum()
        dividends = (grp["dividends_per_share"].fillna(0) * shares.reindex(grp.index).fillna(0)).clip(lower=0)
        # Cap dividends at 2x net_income per firm to remove outliers
        div_cap = (grp["net_income"].abs() * 2).clip(lower=0)
        dividends = dividends.clip(upper=div_cap).sum()
        buybacks = grp["buyback_amount"].fillna(0).abs().sum()
        net_income = grp["net_income"].sum()
        ocf = grp["operating_cash_flow"].sum()

        # Kalecki: Profits = Investment + Capitalist Consumption (dividends + buybacks)
        kalecki_rhs = capex + dividends + buybacks
        kalecki_gap = net_income - kalecki_rhs

        results.append({
            "fiscal_year": year,
            "n_firms": grp["cik"].nunique(),
            "profits_bn": net_income / 1e9,
            "investment_bn": capex / 1e9,
            "dividends_bn": dividends / 1e9,
            "buybacks_bn": buybacks / 1e9,
            "kalecki_rhs_bn": kalecki_rhs / 1e9,
            "kalecki_gap_bn": kalecki_gap / 1e9,
            "gap_pct_profits": kalecki_gap / net_income if net_income != 0 else np.nan,
            "investment_share": capex / kalecki_rhs if kalecki_rhs > 0 else np.nan,
            "distribution_share": (dividends + buybacks) / kalecki_rhs if kalecki_rhs > 0 else np.nan,
            "buyback_share_of_dist": buybacks / (dividends + buybacks) if (dividends + buybacks) > 0 else np.nan,
        })

    out = pd.DataFrame(results)
    path = DATA_DIR / "T01_kalecki.csv"
    out.to_csv(path, index=False)
    print(f"Saved: {path} ({len(out):,} rows)")

    print(f"\n{'=' * 70}")
    print(f"KALECKI PROFIT EQUATION: Profits = Investment + Distribution")
    print(f"{'=' * 70}")
    print(f"{'Year':>6s}  {'Profits':>10s}  {'Invest':>10s}  {'Divid':>10s}  {'Buyback':>10s}  {'RHS':>10s}  {'Gap':>10s}  {'InvShr':>7s}")
    for _, r in out.iterrows():
        print(f"  {int(r['fiscal_year'])}  ${r['profits_bn']:>8,.0f}B  ${r['investment_bn']:>8,.0f}B  "
              f"${r['dividends_bn']:>8,.0f}B  ${r['buybacks_bn']:>8,.0f}B  ${r['kalecki_rhs_bn']:>8,.0f}B  "
              f"${r['kalecki_gap_bn']:>8,.0f}B  {r['investment_share']:.0%}" if pd.notna(r['investment_share']) else "")

    recent = out[out["fiscal_year"] >= 2020]
    if not recent.empty:
        avg_inv_share = recent["investment_share"].median()
        avg_dist_share = recent["distribution_share"].median()
        avg_bb_share = recent["buyback_share_of_dist"].median()
        print(f"\n--- 2020s Averages ---")
        print(f"  Investment share of Kalecki RHS: {avg_inv_share:.0%}")
        print(f"  Distribution share:             {avg_dist_share:.0%}")
        print(f"  Buybacks as % of distributions: {avg_bb_share:.0%}")
        if avg_dist_share > avg_inv_share:
            print(f"  FINANCIALIZED: Distributions exceed investment — profits driven by extraction, not accumulation")


if __name__ == "__main__":
    run()
