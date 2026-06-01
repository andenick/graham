#!/usr/bin/env python3
"""
B02: Buyback Economy

How much cash goes to buybacks vs productive investment?
Tracks buyback/capex ratio, share count changes, total shareholder yield.
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base.parquet"


def analyze(df: pd.DataFrame) -> pd.DataFrame:
    results = []
    for year, grp in df.groupby("fiscal_year"):
        capex = grp["capital_expenditures"].abs().sum() if grp["capital_expenditures"].notna().any() else 0
        buyback = grp["buyback_amount"].sum() if "buyback_amount" in grp.columns and grp["buyback_amount"].notna().any() else 0

        has_div = grp["dividends_per_share"].notna() & grp["shares_out_bs"].notna()
        div = (grp.loc[has_div, "dividends_per_share"] * grp.loc[has_div, "shares_out_bs"]).sum() if has_div.any() else 0

        ni = grp["net_income"].sum() if grp["net_income"].notna().any() else 0

        row = {
            "fiscal_year": year,
            "n_firms": grp["cik"].nunique(),
            "total_capex_bn": capex / 1e9,
            "total_buybacks_bn": buyback / 1e9,
            "total_dividends_bn": div / 1e9,
            "total_distribution_bn": (buyback + div) / 1e9,
            "total_net_income_bn": ni / 1e9,
        }

        if capex > 0:
            row["buyback_to_capex"] = buyback / capex
            row["distribution_to_capex"] = (buyback + div) / capex
        if ni > 0:
            row["buyback_pct_ni"] = buyback / ni
            row["distribution_pct_ni"] = (buyback + div) / ni

        # Share count change (proxy for net buybacks)
        prev_year = df[df["fiscal_year"] == year - 1]
        if not prev_year.empty and "shares_out_bs" in df.columns:
            curr_shares = grp[grp["shares_out_bs"].notna()].groupby("cik")["shares_out_bs"].last()
            prev_shares = prev_year[prev_year["shares_out_bs"].notna()].groupby("cik")["shares_out_bs"].last()
            common = curr_shares.index.intersection(prev_shares.index)
            if len(common) > 100:
                change = (curr_shares.loc[common] - prev_shares.loc[common]) / prev_shares.loc[common]
                row["median_share_change"] = change.median()
                row["pct_shrinking_shares"] = (change < -0.01).mean()

        results.append(row)

    return pd.DataFrame(results)


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    result = analyze(df)

    out = DATA_DIR / "B02_buyback_economy.csv"
    result.to_csv(out, index=False)
    print(f"Saved: {out} ({len(result)} years)")

    print(f"\n--- B02: Buyback Economy ---")
    for s, e in [(2005, 2009), (2010, 2014), (2015, 2019), (2020, 2025)]:
        dec = result[(result["fiscal_year"] >= s) & (result["fiscal_year"] <= e)]
        if not dec.empty:
            print(f"  {s}-{e}: Buyback/capex={dec.get('buyback_to_capex', pd.Series()).mean():.2f}, "
                  f"Buybacks={dec['total_buybacks_bn'].mean():.0f}B, "
                  f"Capex={dec['total_capex_bn'].mean():.0f}B")


if __name__ == "__main__":
    run()
