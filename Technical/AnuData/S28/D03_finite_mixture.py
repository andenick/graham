#!/usr/bin/env python3
"""
D03: Finite Mixture Model — latent firm types via EM algorithm.

Estimates 2-4 Gaussian components to classify firms as
productive, extractive, or zombie. Tests type persistence.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base_clean.parquet"
MIN_YEAR = 2008


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    df = df[df["fiscal_year"] >= MIN_YEAR].copy()
    df = df.dropna(subset=["roa", "total_assets"])
    df = df[df["total_assets"] > 0]
    print(f"Loaded {len(df):,} rows")

    # Features
    df["inv_rate"] = df["capital_expenditures"].fillna(0).abs() / df["total_assets"]
    df["buyback_rate"] = df["buyback_amount"].fillna(0).abs() / df["total_assets"]
    df["leverage"] = df["debt_to_equity"].fillna(0)

    features = ["roa", "inv_rate", "buyback_rate", "leverage"]
    data = df[features].copy()

    # Aggressive winsorize to prevent outlier clusters
    clip_bounds = {"roa": (-1, 1), "inv_rate": (0, 0.3), "buyback_rate": (0, 0.2), "leverage": (-5, 20)}
    for col in features:
        lo, hi = clip_bounds.get(col, (data[col].quantile(0.02), data[col].quantile(0.98)))
        data[col] = data[col].clip(lo, hi)

    data = data.dropna()
    valid_idx = data.index
    print(f"Feature matrix: {len(data):,} observations")

    # Standardize
    scaler = StandardScaler()
    X = scaler.fit_transform(data)

    # Fit GMM for K=2,3,4
    print("\n=== Model Selection ===")
    results = {}
    for k in [2, 3, 4]:
        gmm = GaussianMixture(n_components=k, covariance_type="full",
                                n_init=5, max_iter=300, random_state=42)
        gmm.fit(X)
        bic = gmm.bic(X)
        aic = gmm.aic(X)
        results[k] = {"model": gmm, "bic": bic, "aic": aic}
        print(f"  K={k}: BIC={bic:.0f}, AIC={aic:.0f}")

    # Select best K by BIC
    best_k = min(results, key=lambda k: results[k]["bic"])
    best_gmm = results[best_k]["model"]
    print(f"\n  Best K={best_k} (by BIC)")

    # Assign types
    labels = best_gmm.predict(X)
    probs = best_gmm.predict_proba(X)

    df.loc[valid_idx, "firm_type"] = labels
    df.loc[valid_idx, "type_confidence"] = probs.max(axis=1)

    # Interpret components by relative position (sort by ROA)
    print(f"\n=== Component Interpretation (K={best_k}) ===")
    centroids = scaler.inverse_transform(best_gmm.means_)
    roa_order = np.argsort([centroids[i][0] for i in range(best_k)])

    label_map_3 = ["distressed", "average", "productive"]
    label_map_4 = ["distressed", "low_profit", "average", "productive"]
    label_map_2 = ["distressed", "viable"]

    if best_k == 2:
        base_labels = label_map_2
    elif best_k == 3:
        base_labels = label_map_3
    else:
        base_labels = label_map_4

    type_labels = [""] * best_k
    for rank, comp_idx in enumerate(roa_order):
        c = centroids[comp_idx]
        roa_c, inv_c, bb_c, lev_c = c
        label = base_labels[rank] if rank < len(base_labels) else f"type_{comp_idx}"
        # Override: if high ROA AND high buyback relative to investment → extractive
        if rank >= best_k - 2 and bb_c > inv_c and bb_c > 0.01:
            label = "extractive"
        type_labels[comp_idx] = label
        n_members = (labels == comp_idx).sum()
        print(f"  Type {comp_idx} ({label}): ROA={roa_c:.3f}, inv={inv_c:.3f}, buyback={bb_c:.3f}, leverage={lev_c:.1f} — {n_members:,} firms ({n_members/len(labels)*100:.1f}%)")

    # Map labels
    type_map = dict(enumerate(type_labels))
    df.loc[valid_idx, "firm_type_label"] = df.loc[valid_idx, "firm_type"].map(type_map)

    # --- Persistence ---
    print("\n=== Type Persistence ===")
    df_sorted = df.loc[valid_idx].sort_values(["cik", "fiscal_year"]).copy()
    df_sorted["type_next"] = df_sorted.groupby("cik")["firm_type"].shift(-1)
    transitions = df_sorted.dropna(subset=["firm_type", "type_next"])

    trans_matrix = pd.crosstab(
        transitions["firm_type"].map(type_map),
        transitions["type_next"].astype(int).map(type_map),
        normalize="index"
    )
    print(trans_matrix.round(3).to_string())

    # Persistence rates
    for i, label in enumerate(type_labels):
        persist = (transitions["firm_type"] == i) & (transitions["type_next"] == i)
        rate = persist.sum() / (transitions["firm_type"] == i).sum() if (transitions["firm_type"] == i).sum() > 0 else 0
        print(f"  {label} persistence: {rate:.1%}")

    # --- Time Trend ---
    print("\n=== Type Shares Over Time ===")
    trend_data = []
    for year in sorted(df.loc[valid_idx, "fiscal_year"].unique()):
        yr_data = df.loc[valid_idx & (df["fiscal_year"] == year)]
        row = {"fiscal_year": year}
        for i, label in enumerate(type_labels):
            row[f"pct_{label}"] = (yr_data["firm_type"] == i).mean() * 100
        trend_data.append(row)

    trend_df = pd.DataFrame(trend_data)
    for _, row in trend_df.iterrows():
        parts = " ".join(f"{label}={row.get(f'pct_{label}', 0):.1f}%" for label in type_labels)
        print(f"  {int(row['fiscal_year'])}: {parts}")

    # --- Sector Composition ---
    print("\n=== Sector × Type (2020+) ===")
    recent = df.loc[valid_idx & (df["fiscal_year"] >= 2020)]
    sector_type = recent.groupby("sector")["firm_type_label"].value_counts(normalize=True).unstack(fill_value=0)
    if "extractive" in sector_type.columns:
        extractive_sectors = sector_type["extractive"].sort_values(ascending=False)
        print("  Most extractive sectors:")
        for sector, pct in extractive_sectors.head(5).items():
            print(f"    {sector[:30]:30s}: {pct:.1%} extractive")

    # Save
    params_data = []
    for i in range(best_k):
        params_data.append({
            "component": i,
            "label": type_labels[i],
            "weight": round(best_gmm.weights_[i], 4),
            **{f"mean_{f}": round(centroids[i][j], 4) for j, f in enumerate(features)},
        })

    pd.DataFrame(params_data).to_csv(DATA_DIR / "D03_mixture_params.csv", index=False)

    firm_types = df.loc[valid_idx, ["cik", "fiscal_year", "firm_type", "firm_type_label", "type_confidence"]].copy()
    firm_types.to_csv(DATA_DIR / "D03_firm_types.csv", index=False)
    print(f"\nSaved: D03_mixture_params.csv, D03_firm_types.csv ({len(firm_types):,} rows)")

    if not trend_df.empty:
        trend_df.to_csv(DATA_DIR / "D03_type_trends.csv", index=False)


if __name__ == "__main__":
    run()
