#!/usr/bin/env python3
"""
D05: Zombies and Interest Rates

Are zombies propped up by cheap money? Counterfactual rate analysis.
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base.parquet"


def analyze(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(subset=["operating_income", "interest_expense", "long_term_debt"])
    df = df[(df["interest_expense"] > 0) & (df["long_term_debt"] > 0)]
    df["icr"] = df["operating_income"] / df["interest_expense"]
    df["implied_rate"] = df["interest_expense"] / df["long_term_debt"]

    results = []
    for year, grp in df.groupby("fiscal_year"):
        if len(grp) < 50:
            continue
        zombie_actual = (grp["icr"] < 1).mean()
        fed_rate = grp["fed_funds_rate"].iloc[0] if "fed_funds_rate" in grp.columns and grp["fed_funds_rate"].notna().any() else np.nan

        row = {
            "fiscal_year": year,
            "n_firms": len(grp),
            "zombie_share_actual": zombie_actual,
            "fed_funds_rate": fed_rate,
            "median_implied_rate": grp["implied_rate"].median(),
        }

        # Counterfactual: what if rates were X% higher?
        for bump in [1, 2, 3, 5]:
            hypothetical_ie = grp["interest_expense"] + (bump / 100) * grp["long_term_debt"]
            hypothetical_icr = grp["operating_income"] / hypothetical_ie
            row[f"zombie_share_plus{bump}pct"] = (hypothetical_icr < 1).mean()

        results.append(row)

    return pd.DataFrame(results)


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    result = analyze(df)

    out = DATA_DIR / "D05_zombies_rates.csv"
    result.to_csv(out, index=False)
    print(f"Saved: {out} ({len(result)} years)")

    print(f"\n--- D05: Zombies and Interest Rates ---")
    recent = result[result["fiscal_year"] >= 2020]
    if not recent.empty:
        print(f"  Current zombie share: {recent['zombie_share_actual'].mean():.1%}")
        print(f"  If rates +1%: {recent['zombie_share_plus1pct'].mean():.1%}")
        print(f"  If rates +3%: {recent['zombie_share_plus3pct'].mean():.1%}")
        print(f"  If rates +5%: {recent['zombie_share_plus5pct'].mean():.1%}")

    if "fed_funds_rate" in result.columns:
        corr = result[["fed_funds_rate", "zombie_share_actual"]].dropna().corr().iloc[0, 1]
        print(f"\n  Correlation (fed funds vs zombie share): {corr:.3f}")


if __name__ == "__main__":
    run()
