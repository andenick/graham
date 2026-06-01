#!/usr/bin/env python3
"""
H17: Markup Cyclicality — Countercyclical or Procyclical?

Countercyclical markups (rise in recession) = market power.
Procyclical markups (fall in recession) = competition.
"""

from pathlib import Path
import numpy as np, pandas as pd
import statsmodels.api as sm

DATA_DIR = Path(__file__).parent / "data"
MARKUP_FILE = Path(__file__).parent.parent / "S02" / "data" / "A03_markup_evolution.csv"
MACRO_FILE = Path(__file__).parent.parent / "S01" / "data" / "fred_macro.parquet"

RECESSION_YEARS = {2001, 2007, 2008, 2009, 2020}

def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    markups = pd.read_csv(MARKUP_FILE)
    print(f"Loaded markups: {len(markups):,} rows")

    macro = pd.read_parquet(MACRO_FILE)
    markups = markups.merge(macro[["year","gdp_deflator","fed_funds_rate","bea_corporate_profits_bn"]].rename(columns={"year":"fiscal_year"}),
                            on="fiscal_year", how="left")

    # Classify cycle phase
    markups["recession"] = markups["fiscal_year"].isin(RECESSION_YEARS).astype(int)

    # GDP growth proxy from deflator
    macro_sorted = macro.sort_values("year")
    macro_sorted["gdp_growth"] = macro_sorted["bea_corporate_profits_bn"].pct_change()

    markups = markups.merge(macro_sorted[["year","gdp_growth"]].rename(columns={"year":"fiscal_year"}),
                            on="fiscal_year", how="left")

    results = []
    for sector in markups["sector"].unique():
        sub = markups[markups["sector"] == sector]
        if len(sub) < 5:
            continue

        mcol = "om_median" if "om_median" in sub.columns else "gm_median"
        if mcol not in sub.columns:
            continue

        rec = sub[sub["recession"]==1][mcol].median()
        exp = sub[sub["recession"]==0][mcol].median()

        cyclicality = "countercyclical" if rec > exp else "procyclical"

        results.append({
            "sector": sector, "markup_recession": rec, "markup_expansion": exp,
            "difference": rec - exp, "cyclicality": cyclicality, "n_years": len(sub)
        })

    out = pd.DataFrame(results)
    path = DATA_DIR / "H17_markup_cyclicality.csv"
    out.to_csv(path, index=False)
    print(f"Saved: {path} ({len(out):,} rows)")

    print(f"\n--- Markup Cyclicality ---")
    out_sorted = out.sort_values("difference", ascending=False)
    for _, row in out_sorted.iterrows():
        print(f"  {row['sector']:30s}  Rec={row['markup_recession']:.3f}  Exp={row['markup_expansion']:.3f}  "
              f"Δ={row['difference']:+.3f}  → {row['cyclicality']}")

    n_counter = (out["cyclicality"]=="countercyclical").sum()
    print(f"\n  {n_counter}/{len(out)} sectors have countercyclical markups (market power)")

if __name__ == "__main__":
    run()
