#!/usr/bin/env python3
"""
S34 A05: Survival analysis by archetype.

For each archetype, compute the median lifespan in panel and the 5-year
survival rate. Survival = firm still has data N years after its first appearance.

Output:
  data/A05_archetype_survival.csv
"""

from pathlib import Path
import pandas as pd
import numpy as np
import os
DATA_ROOT = Path(os.environ.get("DATA_ROOT", "data"))

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
PANEL_PATH = DATA_ROOT / "graham_base.parquet"

archetypes = pd.read_parquet(DATA_DIR / "industry_archetypes.parquet")
archetypes["cik"] = archetypes["cik"].astype(str)
panel = pd.read_parquet(PANEL_PATH)[["cik", "fiscal_year"]]
panel["cik"] = panel["cik"].astype(str)

life = (panel.groupby("cik")["fiscal_year"]
        .agg(first_year="min", last_year="max", n_years="count").reset_index())
life["lifespan"] = life["last_year"] - life["first_year"] + 1
# Censoring: firms still active in 2025 are right-censored
life["censored"] = life["last_year"] >= 2025

m = archetypes.merge(life, on="cik", how="left")

records = []
for arch, sub in m.groupby("archetype_label"):
    n = len(sub)
    if n < 30:
        continue
    n_5yr = (sub["lifespan"] >= 5).sum()
    n_10yr = (sub["lifespan"] >= 10).sum()
    records.append({
        "archetype_label": arch,
        "industry_group": sub["industry_group"].iloc[0],
        "n": n,
        "median_lifespan": sub["lifespan"].median(),
        "mean_lifespan": sub["lifespan"].mean(),
        "p25_lifespan": sub["lifespan"].quantile(0.25),
        "survival_5yr": n_5yr / n,
        "survival_10yr": n_10yr / n,
        "pct_censored": sub["censored"].mean(),
    })

out = pd.DataFrame(records).sort_values(["industry_group", "median_lifespan"], ascending=[True, False])
out.to_csv(DATA_DIR / "A05_archetype_survival.csv", index=False)

print(f"[A05] Wrote {len(out)} archetype rows")
print("\n[A05] Lifespan by archetype (top by median):")
for _, r in out.nlargest(10, "median_lifespan").iterrows():
    print(f"  {r['archetype_label']:30s}  median={r['median_lifespan']:.0f}yr  "
          f"surv5y={r['survival_5yr']*100:.0f}%  N={r['n']:,}")
print("\n[A05] Shortest-lived archetypes:")
for _, r in out.nsmallest(10, "median_lifespan").iterrows():
    print(f"  {r['archetype_label']:30s}  median={r['median_lifespan']:.0f}yr  "
          f"surv5y={r['survival_5yr']*100:.0f}%  N={r['n']:,}")
