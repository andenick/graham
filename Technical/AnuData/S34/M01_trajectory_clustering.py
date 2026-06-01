#!/usr/bin/env python3
"""
S34 M01: Within-industry trajectory clustering (KMeans).

For each industry group with N >= 200, cluster firms into K=6 archetypes
using the 30-feature trajectory vector from L01.

KMeans is chosen for speed and reproducibility (vs HMM/DTW). Standardize
features within group before clustering. Result: each firm gets an archetype
label of the form "{industry_group}_arch{0..5}".

Output:
  data/industry_archetypes.parquet  (cik, industry_group, archetype_id,
                                      cluster_distance)
  data/cluster_centroids.csv        (centroid feature values per archetype)
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import QuantileTransformer, StandardScaler

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"

K_DEFAULT = 6
MIN_FIRMS_PER_GROUP = 200

feat = pd.read_parquet(DATA_DIR / "trajectory_features.parquet")
groups = pd.read_csv(DATA_DIR / "industry_groups.csv", dtype={"cik": str})
feat["cik"] = feat["cik"].astype(str)
df = feat.merge(groups[["cik", "industry_group"]], on="cik", how="left")

# Drop _cv features — they explode for low-mean cases and don't cluster well.
# Keep level (_mean) and trend (_slope) — these are the interpretable archetype features.
feature_cols = [c for c in df.columns if any(c.endswith(s)
                for s in ["_mean", "_slope"])]
print(f"[M01] {len(feature_cols)} feature cols, {len(df)} firms")

assignments = []
centroids_records = []
for grp, sub in df.groupby("industry_group"):
    if len(sub) < MIN_FIRMS_PER_GROUP:
        continue
    X = sub[feature_cols].copy()
    # Replace inf with NaN, then fill NaN with column median (within group)
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.fillna(X.median(numeric_only=True))
    # Any remaining NaN (entire column NaN) -> drop col
    X = X.dropna(axis=1, how="any")
    # Drop columns that are all-NaN (no median)
    X = X.dropna(axis=1, how="all")
    cols_used = X.columns.tolist()
    if X.empty:
        continue
    # QuantileTransformer maps each feature to uniform [0,1] - robust to outliers
    # so KMeans isn't dominated by a few extreme firms.
    qt = QuantileTransformer(n_quantiles=min(1000, len(X)), random_state=42, output_distribution="normal")
    Xs = qt.fit_transform(X.values)
    km = KMeans(n_clusters=K_DEFAULT, random_state=42, n_init=10)
    labels = km.fit_predict(Xs)
    dists = km.transform(Xs).min(axis=1)

    for cik, lbl, d in zip(sub["cik"].values, labels, dists):
        assignments.append({"cik": cik, "industry_group": grp,
                            "archetype_id": int(lbl),
                            "archetype_label": f"{grp}_arch{lbl}",
                            "cluster_distance": float(d)})

    # Centroids back in original feature space (inverse_transform on QT)
    centroids_orig = qt.inverse_transform(km.cluster_centers_)
    for k in range(K_DEFAULT):
        rec = {"industry_group": grp, "archetype_id": k,
               "archetype_label": f"{grp}_arch{k}",
               "n_firms": int((labels == k).sum())}
        for ci, col in enumerate(cols_used):
            rec[col] = float(centroids_orig[k, ci])
        centroids_records.append(rec)

assign_df = pd.DataFrame(assignments)
cent_df = pd.DataFrame(centroids_records)

assign_df.to_parquet(DATA_DIR / "industry_archetypes.parquet", index=False)
cent_df.to_csv(DATA_DIR / "cluster_centroids.csv", index=False)

print(f"[M01] Wrote {len(assign_df):,} firm assignments")
print(f"[M01] Wrote {len(cent_df):,} centroids")
print("\n[M01] Archetype counts per industry group:")
for grp, sub in assign_df.groupby("industry_group"):
    counts = sub["archetype_id"].value_counts().sort_index()
    counts_str = ", ".join(f"a{k}:{n}" for k, n in counts.items())
    print(f"  {grp:25s}  {counts_str}")
