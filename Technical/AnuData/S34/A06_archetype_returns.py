#!/usr/bin/env python3
"""
S34 A06: Forward returns by archetype.

For each archetype, compute median 1/3/5-year forward annualized return across
all firm-years assigned to that archetype.

Output:
  data/A06_archetype_returns.csv
"""

from pathlib import Path
import pandas as pd
import os
DATA_ROOT = Path(os.environ.get("DATA_ROOT", "data"))

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
PANEL_PATH = DATA_ROOT / "graham_base.parquet"

archetypes = pd.read_parquet(DATA_DIR / "industry_archetypes.parquet")
archetypes["cik"] = archetypes["cik"].astype(str)
panel = pd.read_parquet(PANEL_PATH)[["cik", "fiscal_year", "close_price"]].dropna()
panel["cik"] = panel["cik"].astype(str)
panel = panel.sort_values(["cik", "fiscal_year"])

for h in [1, 3, 5]:
    panel[f"fwd_{h}y"] = (panel.groupby("cik")["close_price"].shift(-h)
                          / panel["close_price"]).pow(1/h) - 1
    panel[f"fwd_{h}y"] = panel[f"fwd_{h}y"].clip(-0.95, 3.0)

# Each firm contributes all its firm-years (with archetype label)
m = archetypes.merge(panel, on="cik", how="left")

records = []
for arch, sub in m.groupby("archetype_label"):
    rec = {"archetype_label": arch, "industry_group": sub["industry_group"].iloc[0],
           "n_firm_years": len(sub)}
    for h in [1, 3, 5]:
        clean = sub[f"fwd_{h}y"].dropna()
        if len(clean) >= 30:
            rec[f"ret_{h}y_median"] = clean.median()
            rec[f"ret_{h}y_mean"] = clean.mean()
            rec[f"ret_{h}y_n"] = len(clean)
    records.append(rec)

out = pd.DataFrame(records).sort_values("ret_5y_median", ascending=False)
out.to_csv(DATA_DIR / "A06_archetype_returns.csv", index=False)

print(f"[A06] Wrote {len(out)} archetype rows")
print("\n[A06] Top 10 archetypes by 5yr median return:")
for _, r in out.head(10).iterrows():
    if pd.notna(r.get("ret_5y_median")):
        print(f"  {r['archetype_label']:35s}  ret5y={r['ret_5y_median']*100:6.2f}%  N={r.get('ret_5y_n',0):,.0f}")
print("\n[A06] Bottom 10 archetypes:")
for _, r in out.tail(10).iterrows():
    if pd.notna(r.get("ret_5y_median")):
        print(f"  {r['archetype_label']:35s}  ret5y={r['ret_5y_median']*100:6.2f}%  N={r.get('ret_5y_n',0):,.0f}")
