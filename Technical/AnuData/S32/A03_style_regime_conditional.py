#!/usr/bin/env python3
"""
S32 A03: Style returns conditional on macro regime.

Regimes:
  - rates: high (fed funds > median) vs low
  - inflation: high (deflator change > median) vs low (proxy from gdp_deflator)
  - recession: NBER (we use 'recession' flag from FRED if present, else proxy
               via fed_funds drop year-over-year)

Output:
  data/A03_style_x_regime.csv
"""

from pathlib import Path
import numpy as np
import pandas as pd
import os
DATA_ROOT = Path(os.environ.get("DATA_ROOT", "data"))

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
PANEL_PATH = DATA_ROOT / "graham_base.parquet"

styles = pd.read_parquet(DATA_DIR / "firm_year_styles.parquet")
panel = pd.read_parquet(PANEL_PATH)[["cik", "fiscal_year", "close_price",
                                     "fed_funds_rate", "gdp_deflator", "market_cap_mn"]
                                     if False else ["cik", "fiscal_year", "close_price",
                                                    "fed_funds_rate", "gdp_deflator"]]

# Regime classification by year (year-level, applied to all firms)
year_macro = panel.groupby("fiscal_year").agg(
    fed_funds=("fed_funds_rate", "mean"),
    deflator=("gdp_deflator", "mean"),
).reset_index()
year_macro["inflation"] = year_macro["deflator"].pct_change()
year_macro["regime_rates"] = np.where(year_macro["fed_funds"] >
                                       year_macro["fed_funds"].median(),
                                       "high", "low")
year_macro["regime_inflation"] = np.where(year_macro["inflation"] >
                                           year_macro["inflation"].median(),
                                           "high", "low")
# Crude recession proxy: years where fed funds dropped > 1pp YoY
year_macro["regime_cycle"] = np.where(year_macro["fed_funds"].diff() < -1.0,
                                       "recession", "expansion")
year_macro = year_macro[["fiscal_year", "regime_rates", "regime_inflation", "regime_cycle"]]

styles = styles.merge(year_macro, on="fiscal_year", how="left")

# Forward 1yr return
prices = panel[["cik", "fiscal_year", "close_price"]].dropna()
prices = prices.sort_values(["cik", "fiscal_year"])
prices["close_next"] = prices.groupby("cik")["close_price"].shift(-1)
prices["fwd_ret_1y"] = prices["close_next"] / prices["close_price"] - 1
# Winsorize: cap at +/- 300% to drop unadjusted splits / pump-and-dumps
prices["fwd_ret_1y"] = prices["fwd_ret_1y"].clip(lower=-0.95, upper=3.0)
styles = styles.merge(prices[["cik", "fiscal_year", "fwd_ret_1y"]],
                      on=["cik", "fiscal_year"], how="left")

flag_cols = [c for c in styles.columns if c.startswith("style_")]
records = []
for regime_col in ["regime_rates", "regime_inflation", "regime_cycle"]:
    for col in flag_cols:
        for regime_val, sub in styles.groupby(regime_col):
            tagged = sub[sub[col].fillna(0).astype(bool)]
            tagged_ret = tagged["fwd_ret_1y"].dropna()
            untagged = sub[~sub[col].fillna(0).astype(bool)]
            untagged_ret = untagged["fwd_ret_1y"].dropna()
            if len(tagged_ret) < 30:
                continue
            records.append({
                "style": col.replace("style_", ""),
                "regime_type": regime_col.replace("regime_", ""),
                "regime_value": regime_val,
                "n_tagged": int(len(tagged_ret)),
                "ret_tagged": tagged_ret.mean(),
                "ret_market": untagged_ret.mean() if len(untagged_ret) else np.nan,
                "excess": tagged_ret.mean() - (untagged_ret.mean() if len(untagged_ret) else 0),
            })

out = pd.DataFrame(records)
out.to_csv(DATA_DIR / "A03_style_x_regime.csv", index=False)

print(f"[A03] Wrote {len(out)} (style,regime) rows")
print("\n[A03] Largest excess returns by regime:")
for regime_col in ["rates", "inflation", "cycle"]:
    top = out[out.regime_type == regime_col].nlargest(5, "excess")
    print(f"\n  Regime: {regime_col}")
    for _, r in top.iterrows():
        print(f"    {r['style']:22s} ({r['regime_value']:9s}) "
              f"excess={r['excess']*100:6.2f}%  N={r['n_tagged']:,}")
