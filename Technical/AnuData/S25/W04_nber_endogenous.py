#!/usr/bin/env python3
"""
W04: Panel-derived recession dating.

HP-filter aggregate ROA to extract cycle, detect peaks/troughs,
compare to NBER dates, test leading indicator properties.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base_clean.parquet"
FRED_MACRO = Path(__file__).parent.parent / "S01" / "data" / "fred_macro.parquet"
MIN_YEAR = 2000

NBER_RECESSIONS = [
    (2001, 2001),
    (2008, 2009),
    (2020, 2020),
]


def hp_filter(y: np.ndarray, lamb: float = 6.25) -> tuple[np.ndarray, np.ndarray]:
    """Hodrick-Prescott filter. Returns (trend, cycle)."""
    n = len(y)
    I = np.eye(n)
    D = np.zeros((n - 2, n))
    for i in range(n - 2):
        D[i, i] = 1
        D[i, i + 1] = -2
        D[i, i + 2] = 1
    trend = np.linalg.solve(I + lamb * D.T @ D, y)
    cycle = y - trend
    return trend, cycle


def detect_turning_points(cycle: np.ndarray, years: np.ndarray) -> list[dict]:
    """Detect peaks and troughs in cycle component."""
    points = []
    for i in range(1, len(cycle) - 1):
        if cycle[i] > cycle[i-1] and cycle[i] > cycle[i+1]:
            points.append({"year": int(years[i]), "type": "peak", "value": round(cycle[i], 4)})
        elif cycle[i] < cycle[i-1] and cycle[i] < cycle[i+1]:
            points.append({"year": int(years[i]), "type": "trough", "value": round(cycle[i], 4)})
    return points


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    df = df[df["fiscal_year"] >= MIN_YEAR].copy()
    df = df.dropna(subset=["roa", "total_assets"])
    df = df[df["total_assets"] > 0]
    print(f"Loaded {len(df):,} rows")

    # Build aggregate series
    agg_data = []
    for year, grp in df.groupby("fiscal_year"):
        ta = grp["total_assets"]
        total_ta = ta.sum()
        if total_ta == 0:
            continue
        w = ta / total_ta

        ie = grp["interest_expense"].fillna(0)
        oi = grp["operating_income"].fillna(0)
        has_debt = ie > 0
        zombie = has_debt & (oi < ie)

        agg_data.append({
            "fiscal_year": year,
            "median_roa": grp["roa"].median(),
            "weighted_roa": (grp["roa"].fillna(0) * w).sum(),
            "inv_rate": grp["capital_expenditures"].fillna(0).abs().sum() / total_ta,
            "zombie_share": zombie.sum() / has_debt.sum() if has_debt.sum() > 0 else 0,
            "neg_earnings_share": (grp["net_income"].fillna(0) < 0).mean(),
            "n_firms": grp["cik"].nunique(),
        })

    agg = pd.DataFrame(agg_data).sort_values("fiscal_year").reset_index(drop=True)
    print(f"Aggregate series: {len(agg)} years")

    # HP filter
    roa_series = agg["weighted_roa"].values
    years = agg["fiscal_year"].values
    trend, cycle = hp_filter(roa_series, lamb=6.25)
    agg["roa_trend"] = trend
    agg["roa_cycle"] = cycle

    # Detect turning points
    turning_points = detect_turning_points(cycle, years)
    tp_df = pd.DataFrame(turning_points)
    print(f"\nDetected turning points:")
    for tp in turning_points:
        print(f"  {tp['year']}: {tp['type']} ({tp['value']:+.4f})")

    # Panel-derived recessions: peak-to-trough with negative cycle
    panel_recessions = []
    for i in range(len(turning_points) - 1):
        if turning_points[i]["type"] == "peak" and turning_points[i+1]["type"] == "trough":
            panel_recessions.append({
                "peak_year": turning_points[i]["year"],
                "trough_year": turning_points[i+1]["year"],
                "duration": turning_points[i+1]["year"] - turning_points[i]["year"],
                "amplitude": round(turning_points[i]["value"] - turning_points[i+1]["value"], 4),
            })

    print(f"\nPanel-derived recessions:")
    for pr in panel_recessions:
        print(f"  {pr['peak_year']}-{pr['trough_year']} (duration={pr['duration']}yr, amplitude={pr['amplitude']:.4f})")

    # Compare to NBER
    print(f"\n=== NBER Comparison ===")
    for start, end in NBER_RECESSIONS:
        matched = [pr for pr in panel_recessions
                   if abs(pr["peak_year"] - start) <= 2 or abs(pr["trough_year"] - end) <= 2]
        if matched:
            pr = matched[0]
            lead = start - pr["peak_year"]
            print(f"  NBER {start}-{end}: matched panel {pr['peak_year']}-{pr['trough_year']} (lead={lead:+d} years)")
        else:
            print(f"  NBER {start}-{end}: NO MATCH in panel")

    # --- Leading Indicator Analysis ---
    print(f"\n=== Leading Indicators ===")
    indicators = ["weighted_roa", "inv_rate", "zombie_share", "neg_earnings_share"]

    # Load FRED for NBER recession indicator
    nber_recession = pd.Series(0, index=years)
    for start, end in NBER_RECESSIONS:
        for y in range(start, end + 1):
            if y in nber_recession.index:
                nber_recession.loc[y] = 1

    lead_results = []
    for indicator in indicators:
        if indicator not in agg.columns:
            continue
        for lag in range(-3, 4):
            shifted = agg[indicator].shift(-lag)
            valid_idx = shifted.notna()
            nber_vals = pd.Series(0.0, index=range(len(agg)))
            for start, end in NBER_RECESSIONS:
                for i, yr in enumerate(agg["fiscal_year"]):
                    if start <= yr <= end:
                        nber_vals.iloc[i] = 1.0
            valid = valid_idx & nber_vals.notna()
            if valid.sum() < 5:
                continue
            corr = np.corrcoef(shifted[valid].values, nber_vals[valid].values)[0, 1]
            lead_results.append({
                "indicator": indicator,
                "lead_lag": lag,
                "correlation": round(corr, 4),
            })

    lead_df = pd.DataFrame(lead_results)
    # Best lead for each indicator
    for indicator in indicators:
        if indicator not in agg.columns:
            continue
        sub = lead_df[lead_df["indicator"] == indicator] if not lead_df.empty else pd.DataFrame()
        if not sub.empty:
            best = sub.loc[sub["correlation"].abs().idxmax()]
            print(f"  {indicator:25s}: best lead={int(best['lead_lag']):+d}yr, ρ={best['correlation']:+.3f}")

    # --- Sector-Level Leading ---
    print(f"\n=== Sectoral Leading Indicators ===")
    sector_leads = []
    for sector in df["sector"].dropna().unique():
        sub = df[df["sector"] == sector]
        s_annual = sub.groupby("fiscal_year")["roa"].median()
        if len(s_annual) < 10:
            continue

        for lag in [-2, -1, 0, 1, 2]:
            shifted = s_annual.shift(-lag)
            common = shifted.dropna().index.intersection(nber_recession.index)
            if len(common) < 5:
                continue
            corr = np.corrcoef(shifted[common].values, nber_recession[common].values)[0, 1]
            sector_leads.append({"sector": sector, "lead_lag": lag, "correlation": round(corr, 4)})

    sector_lead_df = pd.DataFrame(sector_leads)
    if not sector_lead_df.empty:
        best_sectors = sector_lead_df.loc[sector_lead_df.groupby("sector")["correlation"].idxmin()]
        best_sectors = best_sectors.sort_values("correlation")
        print("  Best leading sectors (most negative correlation with recession):")
        for _, row in best_sectors.head(5).iterrows():
            print(f"    {row['sector'][:30]:30s}: lead={int(row['lead_lag']):+d}yr, ρ={row['correlation']:+.3f}")

    # Save
    agg.to_csv(DATA_DIR / "W04_panel_recessions.csv", index=False)
    print(f"\nSaved: W04_panel_recessions.csv")

    comparison = pd.DataFrame({
        "source": ["panel"] * len(panel_recessions) + ["NBER"] * len(NBER_RECESSIONS),
        "start": [pr["peak_year"] for pr in panel_recessions] + [s for s, e in NBER_RECESSIONS],
        "end": [pr["trough_year"] for pr in panel_recessions] + [e for s, e in NBER_RECESSIONS],
    })
    comparison.to_csv(DATA_DIR / "W04_nber_comparison.csv", index=False)
    print(f"Saved: W04_nber_comparison.csv")

    if not lead_df.empty:
        lead_df.to_csv(DATA_DIR / "W04_leading_indicators.csv", index=False)


if __name__ == "__main__":
    run()
