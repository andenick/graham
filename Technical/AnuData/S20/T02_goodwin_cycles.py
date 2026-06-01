#!/usr/bin/env python3
"""
T02: Goodwin Predator-Prey Cycles.

Tests capitalism as a Lotka-Volterra system:
  profit_share ↔ capacity_utilization oscillations.
Phase diagrams, spectral analysis, parameter estimation.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal
from scipy.optimize import curve_fit

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base_clean.parquet"
FRED_MACRO = Path(__file__).parent.parent / "S01" / "data" / "fred_macro.parquet"
MIN_YEAR = 2000


def build_goodwin_series(df: pd.DataFrame) -> pd.DataFrame:
    """Construct profit share and capacity utilization proxies."""
    results = []
    for year, grp in df.groupby("fiscal_year"):
        ta = grp["total_assets"].fillna(0)
        total_ta = ta.sum()
        if total_ta == 0:
            continue

        # Profit share = 1 - labor share
        # Labor share proxy = SGA / revenue
        sga = grp["sga_expense"].fillna(0).sum()
        rev = grp["revenue"].fillna(0).sum()
        labor_share = sga / rev if rev > 0 else np.nan
        profit_share = 1 - labor_share if pd.notna(labor_share) else np.nan

        # Capacity utilization proxy = revenue / total_assets
        cap_util = rev / total_ta if total_ta > 0 else np.nan

        # Investment rate
        capex = grp["capital_expenditures"].fillna(0).abs().sum()
        inv_rate = capex / total_ta

        # Employment proxy (count of firms with positive revenue as activity indicator)
        active = (grp["revenue"].fillna(0) > 0).sum()
        employment_proxy = active / len(grp) if len(grp) > 0 else np.nan

        results.append({
            "fiscal_year": year,
            "profit_share": profit_share,
            "labor_share": labor_share,
            "capacity_utilization": cap_util,
            "investment_rate": inv_rate,
            "employment_proxy": employment_proxy,
            "n_firms": grp["cik"].nunique(),
        })

    return pd.DataFrame(results).sort_values("fiscal_year").reset_index(drop=True)


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    df = df[df["fiscal_year"] >= MIN_YEAR].copy()
    df = df.dropna(subset=["total_assets"])
    df = df[df["total_assets"] > 0]
    print(f"Loaded {len(df):,} records")

    # Build aggregate series
    agg = build_goodwin_series(df)
    print(f"Aggregate series: {len(agg)} years")

    # --- Phase Diagram ---
    print("\n=== Goodwin Phase Diagram ===")
    phase = agg[["fiscal_year", "profit_share", "capacity_utilization"]].dropna()
    print(f"Phase data: {len(phase)} years")

    # Direction of motion
    phase["d_profit_share"] = phase["profit_share"].diff()
    phase["d_cap_util"] = phase["capacity_utilization"].diff()

    # Classify quadrants
    ps_mean = phase["profit_share"].mean()
    cu_mean = phase["capacity_utilization"].mean()
    phase["quadrant"] = "center"
    phase.loc[(phase["profit_share"] > ps_mean) & (phase["capacity_utilization"] > cu_mean), "quadrant"] = "boom"
    phase.loc[(phase["profit_share"] > ps_mean) & (phase["capacity_utilization"] <= cu_mean), "quadrant"] = "squeeze"
    phase.loc[(phase["profit_share"] <= ps_mean) & (phase["capacity_utilization"] > cu_mean), "quadrant"] = "recovery"
    phase.loc[(phase["profit_share"] <= ps_mean) & (phase["capacity_utilization"] <= cu_mean), "quadrant"] = "bust"

    phase.to_csv(DATA_DIR / "T02_goodwin_phase.csv", index=False)
    print(f"Saved: {DATA_DIR / 'T02_goodwin_phase.csv'}")

    for _, row in phase.iterrows():
        yr = int(row["fiscal_year"])
        ps = row["profit_share"]
        cu = row["capacity_utilization"]
        q = row["quadrant"]
        print(f"  {yr}: π={ps:.3f}, u={cu:.3f} [{q}]")

    # --- Spectral Analysis ---
    print("\n=== Spectral Analysis ===")
    ps_series = agg["profit_share"].dropna().values
    if len(ps_series) >= 8:
        # Detrend
        ps_detrended = ps_series - np.polyval(np.polyfit(range(len(ps_series)), ps_series, 1), range(len(ps_series)))

        freqs, power = signal.periodogram(ps_detrended, fs=1.0)
        if len(freqs) > 1:
            peak_idx = np.argmax(power[1:]) + 1
            peak_freq = freqs[peak_idx]
            peak_period = 1 / peak_freq if peak_freq > 0 else np.inf
            print(f"  Dominant cycle period: {peak_period:.1f} years")
            print(f"  Peak frequency: {peak_freq:.3f}/year")

            spectral_data = pd.DataFrame({
                "frequency": freqs,
                "power": power,
                "period_years": [1/f if f > 0 else np.inf for f in freqs],
            })
            spectral_data.to_csv(DATA_DIR / "T02_spectral.csv", index=False)
    else:
        print("  Insufficient data for spectral analysis")

    # --- Lotka-Volterra Parameter Estimation ---
    print("\n=== Lotka-Volterra Estimation ===")
    ps = agg["profit_share"].dropna().values
    cu = agg["capacity_utilization"].dropna().values

    if len(ps) >= 10 and len(cu) >= 10:
        # du/dt = u(α - βv) → capacity_utilization growth = f(profit_share)
        # dv/dt = -v(γ - δu) → profit_share growth = f(capacity_utilization)

        # Align lengths, filter near-zero values
        min_len = min(len(ps), len(cu))
        ps = ps[:min_len]
        cu = cu[:min_len]

        # Use log-differences (handles zeros properly)
        ps_pos = np.where(ps > 0.01, ps, np.nan)
        cu_pos = np.where(cu > 0.01, cu, np.nan)
        dv = np.diff(np.log(np.where(np.isfinite(ps_pos), ps_pos, np.nan)))
        du = np.diff(np.log(np.where(np.isfinite(cu_pos), cu_pos, np.nan)))

        # Remove NaN/inf
        valid = np.isfinite(du) & np.isfinite(dv) & np.isfinite(ps[:-1]) & np.isfinite(cu[:-1])
        du_clean = du[valid]
        dv_clean = dv[valid]
        ps_clean = ps[:-1][valid]
        cu_clean = cu[:-1][valid]

        if len(du_clean) >= 5:
            # Equation 1: du/u = α - β*v → linear regression
            from numpy.linalg import lstsq
            A1 = np.column_stack([np.ones(len(ps_clean)), ps_clean])
            params1, _, _, _ = lstsq(A1, du_clean, rcond=None)
            alpha, neg_beta = params1
            beta = -neg_beta

            # Equation 2: dv/v = -γ + δ*u → linear regression
            A2 = np.column_stack([np.ones(len(cu_clean)), cu_clean])
            params2, _, _, _ = lstsq(A2, dv_clean, rcond=None)
            neg_gamma, delta = params2
            gamma = -neg_gamma

            param_results = {
                "alpha": round(alpha, 4),
                "beta": round(beta, 4),
                "gamma": round(gamma, 4),
                "delta": round(delta, 4),
                "equilibrium_u": round(gamma / delta, 4) if delta != 0 else np.nan,
                "equilibrium_v": round(alpha / beta, 4) if beta != 0 else np.nan,
                "implied_period": round(2 * np.pi / np.sqrt(alpha * gamma), 1) if alpha * gamma > 0 else np.nan,
            }

            print(f"  α (u growth rate): {alpha:.4f}")
            print(f"  β (v dampens u): {beta:.4f}")
            print(f"  γ (v decay rate): {gamma:.4f}")
            print(f"  δ (u stimulates v): {delta:.4f}")
            if alpha * gamma > 0:
                print(f"  Implied cycle period: {param_results['implied_period']:.1f} years")

            pd.DataFrame([param_results]).to_csv(DATA_DIR / "T02_goodwin_parameters.csv", index=False)
            print(f"Saved: {DATA_DIR / 'T02_goodwin_parameters.csv'}")
        else:
            print("  Insufficient valid observations for estimation")

    # --- Sector-Level Phase Diagrams ---
    print("\n=== Sector-Level Goodwin Dynamics ===")
    sector_results = []
    for sector in sorted(df["sector"].dropna().unique()):
        sub = df[df["sector"] == sector]
        if sub["cik"].nunique() < 50:
            continue
        s_agg = build_goodwin_series(sub)
        if len(s_agg) < 5:
            continue

        ps_vals = s_agg["profit_share"].dropna()
        cu_vals = s_agg["capacity_utilization"].dropna()

        if len(ps_vals) >= 5:
            # Correlation between d(profit_share) and d(cap_util)
            d_ps = ps_vals.diff().dropna()
            d_cu = cu_vals.diff().dropna()
            common = min(len(d_ps), len(d_cu))
            if common >= 3:
                corr = np.corrcoef(d_ps.values[:common], d_cu.values[:common])[0, 1]
                sector_results.append({
                    "sector": sector,
                    "mean_profit_share": round(ps_vals.mean(), 4),
                    "std_profit_share": round(ps_vals.std(), 4),
                    "mean_cap_util": round(cu_vals.mean(), 4),
                    "phase_correlation": round(corr, 3),
                    "n_years": len(s_agg),
                    "cycle_type": "procyclical" if corr > 0.2 else ("countercyclical" if corr < -0.2 else "acyclical"),
                })

    if sector_results:
        sector_df = pd.DataFrame(sector_results)
        sector_df.to_csv(DATA_DIR / "T02_sector_goodwin.csv", index=False)
        print(f"Saved: {DATA_DIR / 'T02_sector_goodwin.csv'}")
        for _, row in sector_df.iterrows():
            print(f"  {row['sector'][:25]:25s}: ρ={row['phase_correlation']:+.3f} ({row['cycle_type']})")


if __name__ == "__main__":
    run()
