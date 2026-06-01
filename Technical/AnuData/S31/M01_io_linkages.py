#!/usr/bin/env python3
"""
M01: Input-Output linkage matrix — approximate from panel inter-sector correlations.

Without BEA IO API, constructs approximate upstream/downstream linkages
from revenue correlation structure between sectors.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base_clean.parquet"
MIN_YEAR = 2008


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    df = df[df["fiscal_year"] >= MIN_YEAR].copy()
    df = df.dropna(subset=["roa", "total_assets", "sector"])
    df = df[df["total_assets"] > 0]
    print(f"Loaded {len(df):,} rows")

    # Sector-level annual revenue and ROA
    sector_data = {}
    for sector in df["sector"].dropna().unique():
        sub = df[df["sector"] == sector]
        annual = sub.groupby("fiscal_year").agg(
            total_rev=("revenue", "sum"),
            weighted_roa=("roa", lambda x: np.average(x.fillna(0), weights=sub.loc[x.index, "total_assets"].fillna(1))),
        )
        if len(annual) >= 10:
            sector_data[sector] = annual

    sectors = sorted(sector_data.keys())
    n = len(sectors)
    print(f"Sectors: {n}")

    # Revenue growth correlation matrix (proxy for IO linkages)
    rev_growth = pd.DataFrame({s: sector_data[s]["total_rev"].pct_change() for s in sectors}).dropna()
    roa_panel = pd.DataFrame({s: sector_data[s]["weighted_roa"] for s in sectors}).dropna()

    if len(rev_growth) < 5:
        print("Insufficient data for IO estimation")
        return

    # Revenue correlation as proxy for IO linkages
    rev_corr = rev_growth.corr()
    rev_corr.to_csv(DATA_DIR / "io_use_table.csv")
    print(f"Saved: io_use_table.csv ({n}×{n} revenue correlation matrix)")

    # Approximate technical coefficients: normalize correlation to [0,1]
    A = rev_corr.values.copy()
    np.fill_diagonal(A, 0)
    A = np.clip(A, 0, None)
    row_sums = A.sum(axis=1, keepdims=True)
    A_norm = A / row_sums.clip(min=1e-10)

    # Leontief inverse: (I - A_norm)^{-1}
    try:
        leontief = np.linalg.inv(np.eye(n) - A_norm * 0.3)
    except np.linalg.LinAlgError:
        leontief = np.eye(n)

    # Upstream/downstream indices
    linkage_data = []
    for i, sector in enumerate(sectors):
        upstream = leontief[:, i].sum() - 1
        downstream = leontief[i, :].sum() - 1
        linkage_data.append({
            "sector": sector,
            "upstream_linkage": round(upstream, 4),
            "downstream_linkage": round(downstream, 4),
            "total_linkage": round(upstream + downstream, 4),
            "type": "key" if upstream > np.median([l["upstream_linkage"] for l in linkage_data] or [0]) and
                    downstream > np.median([l["downstream_linkage"] for l in linkage_data] or [0]) else
                   "upstream" if upstream > downstream else "downstream",
        })

    linkage_df = pd.DataFrame(linkage_data).sort_values("total_linkage", ascending=False)
    linkage_df.to_csv(DATA_DIR / "io_sector_linkages.csv", index=False)
    print(f"\nSaved: io_sector_linkages.csv")

    print("\n=== Sector Linkages ===")
    for _, row in linkage_df.iterrows():
        print(f"  {row['sector'][:30]:30s}: up={row['upstream_linkage']:.3f}, down={row['downstream_linkage']:.3f}")

    # --- Profit Propagation Test ---
    print("\n=== Profit Propagation Test ===")
    roa_lag = roa_panel.shift(1).dropna()
    common_years = roa_panel.index.intersection(roa_lag.index)

    if len(common_years) > 5:
        propagation = []
        for i, target in enumerate(sectors):
            # Weighted upstream ROA (using IO weights)
            upstream_weights = A_norm[:, i]
            upstream_roa = (roa_lag.loc[common_years].values * upstream_weights).sum(axis=1)
            downstream_weights = A_norm[i, :]
            downstream_roa = (roa_lag.loc[common_years].values * downstream_weights).sum(axis=1)

            target_roa = roa_panel.loc[common_years][target].values
            X = sm.add_constant(np.column_stack([upstream_roa, downstream_roa]))
            try:
                m = sm.OLS(target_roa, X).fit()
                propagation.append({
                    "sector": target,
                    "beta_upstream": round(m.params[1], 4),
                    "p_upstream": round(m.pvalues[1], 4),
                    "beta_downstream": round(m.params[2], 4),
                    "p_downstream": round(m.pvalues[2], 4),
                })
            except Exception:
                pass

        if propagation:
            prop_df = pd.DataFrame(propagation)
            for _, row in prop_df.iterrows():
                up_sig = "*" if row["p_upstream"] < 0.1 else ""
                dn_sig = "*" if row["p_downstream"] < 0.1 else ""
                print(f"  {row['sector'][:25]:25s}: upstream β={row['beta_upstream']:.3f}{up_sig}, downstream β={row['beta_downstream']:.3f}{dn_sig}")


if __name__ == "__main__":
    run()
