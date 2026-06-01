#!/usr/bin/env python3
"""
D04: TCJA Tax Windfall Destination

Where did the tax savings from the 2017 Tax Cuts and Jobs Act go?
Difference-in-difference: treated (high ETR cut) vs control (already low ETR).
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base.parquet"


def analyze(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(subset=["income_tax_expense", "income_before_tax", "revenue"])
    df = df[df["income_before_tax"] > 0]
    df["etr"] = df["income_tax_expense"] / df["income_before_tax"]
    df = df[(df["etr"] >= 0) & (df["etr"] <= 0.6)]

    pre = df[df["fiscal_year"].isin([2015, 2016, 2017])]
    post = df[df["fiscal_year"].isin([2018, 2019, 2020])]

    pre_etr = pre.groupby("cik")["etr"].mean()
    post_etr = post.groupby("cik")["etr"].mean()
    common = pre_etr.index.intersection(post_etr.index)
    etr_change = post_etr.loc[common] - pre_etr.loc[common]

    treated = etr_change[etr_change < -0.05].index
    control = etr_change[(etr_change >= -0.02) & (etr_change <= 0.02)].index

    channels = ["capital_expenditures", "buyback_amount", "cash_and_equivalents", "long_term_debt"]
    available = [c for c in channels if c in df.columns]

    results = []
    for group_name, ciks in [("treated", treated), ("control", control)]:
        pre_grp = df[(df["cik"].isin(ciks)) & (df["fiscal_year"].isin([2015, 2016, 2017]))]
        post_grp = df[(df["cik"].isin(ciks)) & (df["fiscal_year"].isin([2018, 2019, 2020]))]

        pre_agg = pre_grp.groupby("cik")[["revenue"] + available].mean()
        post_agg = post_grp.groupby("cik")[["revenue"] + available].mean()
        common_grp = pre_agg.index.intersection(post_agg.index)

        for channel in available:
            pre_ratio = (pre_agg.loc[common_grp, channel] / pre_agg.loc[common_grp, "revenue"]).mean()
            post_ratio = (post_agg.loc[common_grp, channel] / post_agg.loc[common_grp, "revenue"]).mean()
            results.append({
                "group": group_name,
                "channel": channel,
                "pre_ratio": pre_ratio,
                "post_ratio": post_ratio,
                "change": post_ratio - pre_ratio,
                "n_firms": len(common_grp),
            })

    return pd.DataFrame(results)


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    result = analyze(df)

    out = DATA_DIR / "D04_tcja_destination.csv"
    result.to_csv(out, index=False)
    print(f"Saved: {out} ({len(result)} rows)")

    print(f"\n--- D04: TCJA Windfall Destination ---")
    treated = result[result["group"] == "treated"]
    control = result[result["group"] == "control"]
    if not treated.empty:
        print(f"  Treated firms: {treated['n_firms'].iloc[0]:,}")
        print(f"  Control firms: {control['n_firms'].iloc[0]:,}")
        print(f"\n  Channel changes (treated - control = DID):")
        for channel in treated["channel"].unique():
            t = treated[treated["channel"] == channel]["change"].iloc[0]
            c = control[control["channel"] == channel]["change"].iloc[0] if channel in control["channel"].values else 0
            did = t - c
            print(f"    {channel:30s} Treated={t:+.4f}, Control={c:+.4f}, DID={did:+.4f}")


if __name__ == "__main__":
    run()
