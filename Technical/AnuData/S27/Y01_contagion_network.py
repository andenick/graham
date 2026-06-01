#!/usr/bin/env python3
"""
Y01: Diebold-Yilmaz Spillover Network.

Directed, time-varying spillover indices from generalized VAR FEVD.
Identifies which sectors transmit vs receive profit rate shocks.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.api import VAR

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base_clean.parquet"
MIN_YEAR = 2008
HORIZON = 5
MIN_SECTOR_OBS = 10


def build_sector_roa_panel(df: pd.DataFrame) -> pd.DataFrame:
    """Construct sector-level annual ROA time series."""
    sector_roa = {}
    for sector in df["sector"].dropna().unique():
        sub = df[df["sector"] == sector]
        annual = []
        for year in sorted(sub["fiscal_year"].unique()):
            grp = sub[sub["fiscal_year"] == year]
            ta = grp["total_assets"].fillna(0)
            total_ta = ta.sum()
            if total_ta > 0 and len(grp) >= 10:
                w_roa = (grp["roa"].fillna(0) * ta / total_ta).sum()
                annual.append({"fiscal_year": year, "roa": w_roa})
        if len(annual) >= MIN_SECTOR_OBS:
            s = pd.DataFrame(annual).set_index("fiscal_year")["roa"]
            sector_roa[sector] = s

    return pd.DataFrame(sector_roa)


def generalized_fevd(var_result, horizon: int) -> np.ndarray:
    """Compute Pesaran-Shin generalized FEVD (order-invariant)."""
    n = var_result.neqs
    sigma = np.array(var_result.sigma_u)
    ma_coeffs = var_result.ma_rep(horizon)

    fevd = np.zeros((n, n))

    for i in range(n):
        for j in range(n):
            e_j = np.zeros(n)
            e_j[j] = 1.0
            sigma_jj = sigma[j, j]

            num = 0.0
            for h in range(horizon + 1):
                psi_h = ma_coeffs[h]
                val = e_j @ sigma @ psi_h[i, :]
                num += val ** 2

            num /= sigma_jj

            denom = 0.0
            for h in range(horizon + 1):
                psi_h = ma_coeffs[h]
                denom += psi_h[i, :] @ sigma @ psi_h[i, :]

            fevd[i, j] = num / denom if denom > 0 else 0

    # Normalize rows to sum to 1 (safeguarded)
    row_sums = fevd.sum(axis=1, keepdims=True)
    row_sums = np.maximum(row_sums, 1e-10)
    fevd = fevd / row_sums
    # Fix any remaining NaN
    fevd = np.nan_to_num(fevd, nan=0.0)
    np.fill_diagonal(fevd, np.maximum(np.diag(fevd), 0.01))

    return fevd


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    df = df[df["fiscal_year"] >= MIN_YEAR].copy()
    df = df.dropna(subset=["roa", "total_assets"])
    df = df[df["total_assets"] > 0]
    print(f"Loaded {len(df):,} rows")

    # Build sector ROA panel
    sector_panel = build_sector_roa_panel(df)
    sector_panel = sector_panel.dropna(axis=1, thresh=MIN_SECTOR_OBS)
    # Drop duplicate/collinear sectors
    drop_sectors = ["Unknown", "Health Care"]  # keep "Healthcare" not "Health Care"
    sector_panel = sector_panel.drop(columns=[c for c in drop_sectors if c in sector_panel.columns], errors="ignore")
    # Check for near-collinear pairs and drop
    corr = sector_panel.corr().abs()
    to_drop = set()
    for i in range(len(corr)):
        for j in range(i+1, len(corr)):
            if corr.iloc[i, j] > 0.95:
                to_drop.add(corr.columns[j])
    sector_panel = sector_panel.drop(columns=list(to_drop), errors="ignore")
    # Standardize
    sector_panel = (sector_panel - sector_panel.mean()) / sector_panel.std()
    sector_panel = sector_panel.dropna()
    sectors = list(sector_panel.columns)
    print(f"\nSector panel: {len(sectors)} sectors × {len(sector_panel)} years")
    print(f"Sectors: {sectors}")

    if len(sector_panel) < 10 or len(sectors) < 3:
        print("ERROR: Insufficient data for VAR")
        return

    # Estimate VAR
    model = VAR(sector_panel)
    max_lag = max(1, min(2, (len(sector_panel) - len(sectors)) // (len(sectors) + 1) - 1))
    var_result = model.fit(max_lag)
    print(f"\nVAR({max_lag}) estimated")

    # Generalized FEVD
    print(f"\nComputing generalized FEVD (H={HORIZON}) ...")
    fevd_matrix = generalized_fevd(var_result, HORIZON)

    # --- Spillover Index ---
    n = len(sectors)
    total_spillover = (fevd_matrix.sum() - np.trace(fevd_matrix)) / n * 100
    print(f"\nTotal Spillover Index: {total_spillover:.1f}%")

    # --- Directional Spillovers ---
    spillover_data = []
    for i, sector in enumerate(sectors):
        to_others = (fevd_matrix[:, i].sum() - fevd_matrix[i, i]) / n * 100
        from_others = (fevd_matrix[i, :].sum() - fevd_matrix[i, i]) / n * 100
        net = to_others - from_others

        spillover_data.append({
            "sector": sector,
            "to_others": round(to_others, 2),
            "from_others": round(from_others, 2),
            "net_spillover": round(net, 2),
            "role": "transmitter" if net > 0 else "receiver",
        })

    spill_df = pd.DataFrame(spillover_data).sort_values("net_spillover", ascending=False)
    spill_df.to_csv(DATA_DIR / "Y01_net_spillovers.csv", index=False)
    print(f"\nSaved: Y01_net_spillovers.csv")

    print("\nNet spillovers (positive = transmitter):")
    for _, row in spill_df.iterrows():
        arrow = "→" if row["net_spillover"] > 0 else "←"
        print(f"  {row['sector'][:30]:30s}: {row['net_spillover']:+.2f}% {arrow} ({row['role']})")

    # --- Network Adjacency Matrix ---
    adj_matrix = pd.DataFrame(fevd_matrix, index=sectors, columns=sectors)
    adj_matrix.to_csv(DATA_DIR / "Y01_network_adjacency.csv")
    print(f"\nSaved: Y01_network_adjacency.csv ({n}×{n})")

    # Binary network (threshold: >5% contribution)
    threshold = 0.05
    binary_network = (fevd_matrix > threshold).astype(int)
    np.fill_diagonal(binary_network, 0)

    # Centrality measures
    degree = binary_network.sum(axis=0) + binary_network.sum(axis=1)
    centrality_data = []
    for i, sector in enumerate(sectors):
        out_degree = binary_network[:, i].sum()
        in_degree = binary_network[i, :].sum()
        centrality_data.append({
            "sector": sector,
            "out_degree": int(out_degree),
            "in_degree": int(in_degree),
            "total_degree": int(degree[i]),
        })

    centrality_df = pd.DataFrame(centrality_data).sort_values("total_degree", ascending=False)
    print("\nNetwork centrality (binary, >5% threshold):")
    for _, row in centrality_df.iterrows():
        print(f"  {row['sector'][:30]:30s}: out={row['out_degree']}, in={row['in_degree']}, total={row['total_degree']}")

    # --- Rolling Window Spillover ---
    print("\n=== Rolling Window Spillover Index ===")
    window = 8
    rolling_spillover = []

    years = sorted(sector_panel.index)
    for end_idx in range(window, len(years) + 1):
        window_data = sector_panel.iloc[end_idx - window:end_idx]
        if len(window_data) < window:
            continue
        try:
            var_w = VAR(window_data).fit(1)
            fevd_w = generalized_fevd(var_w, HORIZON)
            si = (fevd_w.sum() - np.trace(fevd_w)) / len(sectors) * 100
            rolling_spillover.append({
                "end_year": years[end_idx - 1],
                "spillover_index": round(si, 2),
                "window": window,
            })
        except Exception:
            pass

    if rolling_spillover:
        roll_df = pd.DataFrame(rolling_spillover)
        roll_df.to_csv(DATA_DIR / "Y01_spillover_index.csv", index=False)
        print(f"Saved: Y01_spillover_index.csv ({len(roll_df)} windows)")

        for _, row in roll_df.iterrows():
            print(f"  {int(row['end_year'])}: Spillover = {row['spillover_index']:.1f}%")
    else:
        print("  Could not compute rolling spillovers")


if __name__ == "__main__":
    run()
