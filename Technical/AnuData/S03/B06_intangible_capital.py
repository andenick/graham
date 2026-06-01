#!/usr/bin/env python3
"""
B06: R&D & Intangible Capital

Knowledge economy structure: R&D intensity, intangible vs tangible capital
ratios by sector over time.
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base.parquet"


def analyze(df: pd.DataFrame) -> pd.DataFrame:
    df = df.dropna(subset=["total_assets"])
    df = df[df["total_assets"] > 0]

    results = []
    for (sector, year), grp in df.groupby(["sector", "fiscal_year"]):
        if len(grp) < 5:
            continue
        ta = grp["total_assets"].sum()
        row = {
            "sector": sector,
            "fiscal_year": year,
            "n_firms": grp["cik"].nunique(),
        }

        if "rd_expense" in grp.columns and grp["rd_expense"].notna().any():
            rd = grp[grp["rd_expense"].notna()]
            row["rd_intensity"] = rd["rd_expense"].sum() / rd["revenue"].sum() if rd["revenue"].sum() > 0 else np.nan
            row["n_rd_firms"] = len(rd)
            row["pct_rd_firms"] = len(rd) / len(grp)

        if "goodwill" in grp.columns and grp["goodwill"].notna().any():
            row["goodwill_to_assets"] = grp["goodwill"].sum() / ta

        if "intangible_assets" in grp.columns and grp["intangible_assets"].notna().any():
            row["intangibles_to_assets"] = grp["intangible_assets"].sum() / ta

        if "ppe_net" in grp.columns and grp["ppe_net"].notna().any():
            row["ppe_to_assets"] = grp["ppe_net"].sum() / ta
            gw = grp["goodwill"].sum() if "goodwill" in grp.columns and grp["goodwill"].notna().any() else 0
            ia = grp["intangible_assets"].sum() if "intangible_assets" in grp.columns and grp["intangible_assets"].notna().any() else 0
            ppe = grp["ppe_net"].sum()
            if ppe > 0:
                row["intangible_to_tangible"] = (gw + ia) / ppe

        results.append(row)

    return pd.DataFrame(results)


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    result = analyze(df)

    out = DATA_DIR / "B06_intangible_capital.csv"
    result.to_csv(out, index=False)
    print(f"Saved: {out} ({len(result):,} rows)")

    print(f"\n--- B06: Intangible Capital ---")
    if "rd_intensity" in result.columns:
        top_rd = result[result["fiscal_year"] >= 2020].groupby("sector")["rd_intensity"].mean()
        top_rd = top_rd.dropna().sort_values(ascending=False).head(8)
        print("  R&D intensity by sector (2020+):")
        for sector, val in top_rd.items():
            print(f"    {sector:30s} {val:.3f}")


if __name__ == "__main__":
    run()
