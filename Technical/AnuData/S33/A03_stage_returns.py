#!/usr/bin/env python3
"""
S33 A03: Forward returns and key accounting metrics by lifecycle stage.

Output:
  data/A03_stage_returns.csv
"""

from pathlib import Path
import numpy as np
import pandas as pd
import os
DATA_ROOT = Path(os.environ.get("DATA_ROOT", "data"))

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
PANEL_PATH = DATA_ROOT / "graham_base.parquet"

life = pd.read_parquet(DATA_DIR / "lifecycle_composite.parquet")
panel = pd.read_parquet(PANEL_PATH)[["cik", "fiscal_year", "close_price", "roa", "roe",
                                     "operating_margin", "free_cash_flow", "revenue",
                                     "market_cap_mn" if False else "shares_outstanding"]]
# market cap from raw
shares = panel["shares_outstanding"]
panel["market_cap_mn"] = (panel["close_price"] * shares) / 1e6

panel = panel.sort_values(["cik", "fiscal_year"])
panel["fwd_ret_1y"] = (panel.groupby("cik")["close_price"].shift(-1) / panel["close_price"] - 1).clip(-0.95, 3.0)
panel["fwd_ret_3y"] = (panel.groupby("cik")["close_price"].shift(-3) / panel["close_price"]).pow(1/3) - 1
panel["fwd_ret_3y"] = panel["fwd_ret_3y"].clip(-0.95, 3.0)
panel["fwd_ret_5y"] = (panel.groupby("cik")["close_price"].shift(-5) / panel["close_price"]).pow(1/5) - 1
panel["fwd_ret_5y"] = panel["fwd_ret_5y"].clip(-0.95, 3.0)
panel["fcf_margin"] = panel["free_cash_flow"] / panel["revenue"].where(panel["revenue"] > 0)

m = life.merge(panel[["cik", "fiscal_year", "fwd_ret_1y", "fwd_ret_3y", "fwd_ret_5y",
                      "roa", "roe", "operating_margin", "fcf_margin", "market_cap_mn"]],
               on=["cik", "fiscal_year"], how="left")

records = []
for stage, sub in m.groupby("lifecycle_composite"):
    rec = {"stage": stage, "n": len(sub),
           "ret_1y_median": sub["fwd_ret_1y"].median(),
           "ret_3y_median": sub["fwd_ret_3y"].median(),
           "ret_5y_median": sub["fwd_ret_5y"].median(),
           "ret_1y_mean": sub["fwd_ret_1y"].mean(),
           "ret_5y_mean": sub["fwd_ret_5y"].mean(),
           "roa_median": sub["roa"].median(),
           "roe_median": sub["roe"].median(),
           "op_margin_median": sub["operating_margin"].median(),
           "fcf_margin_median": sub["fcf_margin"].median(),
           "mcap_median_mn": sub["market_cap_mn"].median()}
    records.append(rec)

out = pd.DataFrame(records).sort_values("ret_5y_median", ascending=False)
out.to_csv(DATA_DIR / "A03_stage_returns.csv", index=False)

print(f"[A03] Wrote {len(out)} stage rows")
print("\n[A03] Forward returns by stage (5yr annualized median):")
for _, r in out.iterrows():
    print(f"  {r['stage']:20s}  ret5y={r['ret_5y_median']*100:6.2f}%  ret1y={r['ret_1y_median']*100:6.2f}%  "
          f"ROA={r['roa_median']*100:5.1f}%  N={r['n']:,}")
