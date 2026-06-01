#!/usr/bin/env python3
"""
C05: Sectoral Turbulence (Entry/Exit)

Entry/exit rates, churn, survival analysis.
Is creative destruction slowing?
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base.parquet"


def analyze(df: pd.DataFrame) -> pd.DataFrame:
    firms_by_year = df.groupby("fiscal_year")["cik"].apply(set)
    years = sorted(firms_by_year.index)

    results = []
    for i in range(1, len(years)):
        year = years[i]
        prev_year = years[i - 1]
        curr = firms_by_year[year]
        prev = firms_by_year[prev_year]

        entrants = curr - prev
        exiters = prev - curr
        continuing = curr & prev

        n_curr = len(curr)
        results.append({
            "fiscal_year": year,
            "n_firms": n_curr,
            "n_entrants": len(entrants),
            "n_exiters": len(exiters),
            "n_continuing": len(continuing),
            "entry_rate": len(entrants) / n_curr if n_curr > 0 else 0,
            "exit_rate": len(exiters) / len(prev) if len(prev) > 0 else 0,
            "churn_rate": (len(entrants) + len(exiters)) / n_curr if n_curr > 0 else 0,
            "net_entry": len(entrants) - len(exiters),
        })

    return pd.DataFrame(results)


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    result = analyze(df)

    out = DATA_DIR / "C05_sectoral_turbulence.csv"
    result.to_csv(out, index=False)
    print(f"Saved: {out} ({len(result)} years)")

    print(f"\n--- C05: Sectoral Turbulence ---")
    for s, e in [(2000, 2009), (2010, 2019), (2020, 2025)]:
        dec = result[(result["fiscal_year"] >= s) & (result["fiscal_year"] <= e)]
        if not dec.empty:
            print(f"  {s}-{e}: Entry={dec['entry_rate'].mean():.1%}, "
                  f"Exit={dec['exit_rate'].mean():.1%}, "
                  f"Churn={dec['churn_rate'].mean():.1%}, "
                  f"Net={dec['net_entry'].mean():+.0f}/yr")


if __name__ == "__main__":
    run()
