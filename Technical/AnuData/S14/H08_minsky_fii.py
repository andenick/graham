#!/usr/bin/env python3
"""
H08: Minsky Financial Instability Index.

Asset-weighted index tracking what fraction of the corporate sector
is in Ponzi finance (can't cover interest from cash flow).
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base.parquet"
MIN_YEAR = 2008


def classify_minsky(df: pd.DataFrame) -> pd.DataFrame:
    """Classify firms into Hedge/Speculative/Ponzi finance."""
    df = df.copy()
    ie = df["interest_expense"].fillna(0)
    oi = df["operating_income"].fillna(0)
    ocf = df["operating_cash_flow"].fillna(0)
    cl = df["current_liabilities"].fillna(0)

    # Hedge: operating income covers interest AND current liabilities
    # Speculative: covers interest but not principal (current liabilities)
    # Ponzi: can't even cover interest
    df["minsky"] = "unknown"
    has_debt = ie > 0
    df.loc[has_debt & (oi >= ie) & (ocf >= ie + cl), "minsky"] = "hedge"
    df.loc[has_debt & (oi >= ie) & (ocf < ie + cl), "minsky"] = "speculative"
    df.loc[has_debt & (oi < ie), "minsky"] = "ponzi"

    return df


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    df = df[df["fiscal_year"] >= MIN_YEAR].copy()
    print(f"Loaded {len(df):,} records")

    df = classify_minsky(df)
    classified = df[df["minsky"] != "unknown"]

    # Asset-weighted FII by year
    results = []
    for year, grp in classified.groupby("fiscal_year"):
        ta = grp["total_assets"].fillna(0)
        total_assets = ta.sum()
        if total_assets == 0:
            continue

        ponzi_assets = ta[grp["minsky"] == "ponzi"].sum()
        spec_assets = ta[grp["minsky"] == "speculative"].sum()
        hedge_assets = ta[grp["minsky"] == "hedge"].sum()

        fii = (ponzi_assets + 0.5 * spec_assets) / total_assets

        results.append({
            "fiscal_year": year,
            "fii": round(fii, 4),
            "pct_hedge": round(hedge_assets / total_assets, 4),
            "pct_speculative": round(spec_assets / total_assets, 4),
            "pct_ponzi": round(ponzi_assets / total_assets, 4),
            "pct_hedge_firms": (grp["minsky"] == "hedge").mean(),
            "pct_spec_firms": (grp["minsky"] == "speculative").mean(),
            "pct_ponzi_firms": (grp["minsky"] == "ponzi").mean(),
            "total_assets_tn": total_assets / 1e12,
            "ponzi_assets_tn": ponzi_assets / 1e12,
            "n_firms": len(grp),
            "fed_funds": grp["fed_funds_rate"].iloc[0],
        })

    out = pd.DataFrame(results)
    path = DATA_DIR / "H08_minsky_fii.csv"
    out.to_csv(path, index=False)
    print(f"Saved: {path} ({len(out):,} rows)")

    # Granger-style lead-lag: does FII predict next year's spread?
    print(f"\n--- Minsky Financial Instability Index ---")
    for _, row in out.iterrows():
        bar = "█" * int(row["fii"] * 50)
        print(f"  {int(row['fiscal_year'])}: FII={row['fii']:.3f} {bar}  "
              f"H={row['pct_hedge_firms']:.0%} S={row['pct_spec_firms']:.0%} P={row['pct_ponzi_firms']:.0%}  "
              f"Ponzi$={row['ponzi_assets_tn']:.1f}T")

    # Sector decomposition
    recent = classified[classified["fiscal_year"] >= 2020]
    if not recent.empty:
        print(f"\n--- Sector Ponzi Share (2020+, by assets) ---")
        for sector in recent["sector"].unique():
            sub = recent[recent["sector"] == sector]
            ta = sub["total_assets"].fillna(0)
            if ta.sum() > 0:
                ponzi_pct = ta[sub["minsky"] == "ponzi"].sum() / ta.sum()
                if ponzi_pct > 0.1:
                    print(f"  {sector:30s}  Ponzi={ponzi_pct:.0%}")


if __name__ == "__main__":
    run()
