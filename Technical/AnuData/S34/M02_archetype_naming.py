#!/usr/bin/env python3
"""
S34 M02: Auto-name archetypes from centroid features.

Uses simple rule-based naming on the dominant z-scored features per archetype:
  - High capex_to_sales_mean + high revenue_growth_slope -> "investing_grower"
  - High roa_mean + low capex_to_sales_mean -> "asset_light_compounder"
  - Negative revenue_growth_slope + negative operating_margin_slope -> "decliner"
  ...

Names are intended as starting suggestions; manual review can refine in
data/archetype_dictionary.md.

Output:
  data/archetype_names.csv
  data/archetype_dictionary.md
"""

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"

cent = pd.read_csv(DATA_DIR / "cluster_centroids.csv")
feature_cols = [c for c in cent.columns if any(c.endswith(s)
                for s in ["_mean", "_slope"])]

# Z-score within industry group
def name_archetype(row, group_means, group_stds):
    sig = []
    for col in feature_cols:
        if pd.isna(row[col]) or group_stds[col] == 0:
            continue
        z = (row[col] - group_means[col]) / group_stds[col]
        if abs(z) >= 1.0:
            sig.append((col, z))
    sig = sorted(sig, key=lambda x: -abs(x[1]))[:4]

    # Rule-based naming
    sig_dict = dict(sig)
    name_parts = []

    # Growth profile
    rev_growth = sig_dict.get("revenue_growth_yoy_mean", 0)
    rev_slope = sig_dict.get("revenue_growth_yoy_slope", 0)
    if rev_growth > 1: name_parts.append("highgrowth")
    elif rev_growth < -1: name_parts.append("shrinking")
    elif rev_slope < -1: name_parts.append("decelerating")

    # Capital intensity
    capex = sig_dict.get("capex_to_sales_mean", 0)
    if capex > 1: name_parts.append("capexheavy")
    elif capex < -1: name_parts.append("assetlight")

    # Profitability
    roa = sig_dict.get("roa_mean", 0)
    op = sig_dict.get("operating_margin_mean", 0)
    if roa > 1 or op > 1: name_parts.append("highROA")
    elif roa < -1: name_parts.append("lossmaking")

    # Distribution
    payout = sig_dict.get("payout_to_ni_mean", 0)
    if payout > 1: name_parts.append("payer")

    # Roll-up signature
    gw = sig_dict.get("goodwill_growth_yoy_mean", 0)
    if gw > 1: name_parts.append("rollup")

    # Volatility
    vol_signals = sum(1 for k, v in sig_dict.items() if k.endswith("_cv") and v > 1)
    if vol_signals >= 3: name_parts.append("volatile")

    # Decline
    op_slope = sig_dict.get("operating_margin_slope", 0)
    if op_slope < -1 and rev_slope < 0: name_parts.append("declining")

    # R&D
    rd = sig_dict.get("rd_to_sales_mean", 0)
    if rd > 1: name_parts.append("RDheavy")

    # Leverage
    lev = sig_dict.get("debt_to_assets_mean", 0)
    if lev > 1: name_parts.append("levered")

    if not name_parts:
        name_parts.append("typical")

    return "-".join(name_parts), [(c, round(v, 2)) for c, v in sig]

records = []
for grp, sub in cent.groupby("industry_group"):
    means = sub[feature_cols].mean()
    stds = sub[feature_cols].std()
    for _, row in sub.iterrows():
        name, top_features = name_archetype(row, means, stds)
        records.append({
            "industry_group": grp,
            "archetype_id": int(row["archetype_id"]),
            "archetype_label": row["archetype_label"],
            "n_firms": int(row["n_firms"]),
            "auto_name": name,
            "top_z_features": str(top_features),
        })

out = pd.DataFrame(records)
out.to_csv(DATA_DIR / "archetype_names.csv", index=False)

# Markdown dictionary
lines = ["# Industry Archetype Dictionary\n",
         "Auto-generated from KMeans centroids in cluster_centroids.csv. ",
         "Manual review/rename encouraged.\n"]
for grp, sub in out.groupby("industry_group"):
    lines.append(f"\n## {grp}\n")
    for _, r in sub.sort_values("archetype_id").iterrows():
        lines.append(f"- **{r['archetype_label']}** (N={r['n_firms']:,}) "
                     f"-> *{r['auto_name']}*")
        lines.append(f"  - Top features: {r['top_z_features']}")
(DATA_DIR / "archetype_dictionary.md").write_text("\n".join(lines))

print(f"[M02] Wrote {len(out)} archetype names")
print("\n[M02] Sample names:")
for _, r in out.head(20).iterrows():
    print(f"  {r['archetype_label']:30s}  {r['auto_name']}  (N={r['n_firms']:,})")
