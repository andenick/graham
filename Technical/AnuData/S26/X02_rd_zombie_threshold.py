#!/usr/bin/env python3
"""
X02: Regression Discontinuity at zombie threshold (ICR=1).

Tests whether crossing ICR=1 causally changes investment behavior.
Sharp RD with local polynomial estimation and McCrary density test.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base_clean.parquet"
MIN_YEAR = 2008
CUTOFF = 1.0


def mccrary_density_test(x: np.ndarray, cutoff: float, n_bins: int = 50) -> dict:
    """Simple McCrary-style density test for manipulation at cutoff."""
    below = x[x < cutoff]
    above = x[x >= cutoff]

    # Bin width
    bw = (x.max() - x.min()) / n_bins
    window = bw * 5

    near_below = x[(x >= cutoff - window) & (x < cutoff)]
    near_above = x[(x >= cutoff) & (x < cutoff + window)]

    density_below = len(near_below) / (window * len(x))
    density_above = len(near_above) / (window * len(x))

    log_diff = np.log(density_above / density_below) if density_below > 0 and density_above > 0 else 0
    se = np.sqrt(1/len(near_below) + 1/len(near_above)) if len(near_below) > 0 and len(near_above) > 0 else 1
    z_stat = log_diff / se

    return {
        "density_below": density_below,
        "density_above": density_above,
        "log_diff": round(log_diff, 4),
        "z_stat": round(z_stat, 3),
        "p_value": round(2 * (1 - stats.norm.cdf(abs(z_stat))), 4),
        "n_below": len(near_below),
        "n_above": len(near_above),
        "manipulation": abs(z_stat) > 1.96,
    }


def local_polynomial_rd(y: np.ndarray, x: np.ndarray, cutoff: float,
                         bandwidth: float, degree: int = 1) -> dict:
    """Estimate RD treatment effect with local polynomial."""
    # Select observations within bandwidth
    mask = np.abs(x - cutoff) <= bandwidth
    y_bw = y[mask]
    x_bw = x[mask]
    treat = (x_bw < cutoff).astype(float)

    if len(y_bw) < 50:
        return {"error": "insufficient observations in bandwidth"}

    # Triangular kernel weights
    weights = 1 - np.abs(x_bw - cutoff) / bandwidth

    # Polynomial terms (centered at cutoff)
    x_centered = x_bw - cutoff

    if degree == 1:
        X = np.column_stack([np.ones(len(x_bw)), treat, x_centered, treat * x_centered])
        col_names = ["const", "treatment", "x", "treatment_x_x"]
    elif degree == 2:
        X = np.column_stack([np.ones(len(x_bw)), treat, x_centered, x_centered**2,
                             treat * x_centered, treat * x_centered**2])
        col_names = ["const", "treatment", "x", "x2", "treatment_x_x", "treatment_x_x2"]
    else:
        X = np.column_stack([np.ones(len(x_bw)), treat, x_centered])
        col_names = ["const", "treatment", "x"]

    try:
        model = sm.WLS(y_bw, X, weights=weights).fit()
        return {
            "tau": round(model.params[1], 6),
            "se": round(model.bse[1], 6),
            "pvalue": round(model.pvalues[1], 4),
            "n_obs": int(len(y_bw)),
            "n_treated": int(treat.sum()),
            "n_control": int((1 - treat).sum()),
            "bandwidth": bandwidth,
            "degree": degree,
        }
    except Exception as e:
        return {"error": str(e)}


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    df = df[df["fiscal_year"] >= MIN_YEAR].copy()
    df = df.dropna(subset=["operating_income", "interest_expense", "total_assets"])
    df = df[df["interest_expense"] > 0]
    df = df[df["total_assets"] > 0]
    print(f"Loaded {len(df):,} rows (firms with positive interest expense)")

    # Running variable: ICR
    df["icr"] = df["operating_income"] / df["interest_expense"]
    df["icr"] = df["icr"].clip(-10, 20)  # reasonable range

    # Outcomes (next year)
    df = df.sort_values(["cik", "fiscal_year"])
    df["inv_rate"] = df["capital_expenditures"].fillna(0).abs() / df["total_assets"]
    df["inv_rate_next"] = df.groupby("cik")["inv_rate"].shift(-1)
    df["leverage_change"] = df.groupby("cik")["debt_to_equity"].diff(1).shift(-1)
    df["survives_2yr"] = df.groupby("cik")["fiscal_year"].transform(
        lambda x: (x.max() - x >= 2).astype(float)
    )

    rd_data = df.dropna(subset=["icr", "inv_rate_next"])
    print(f"RD sample: {len(rd_data):,} obs")
    print(f"  Below cutoff (zombie): {(rd_data['icr'] < CUTOFF).sum():,}")
    print(f"  Above cutoff (viable): {(rd_data['icr'] >= CUTOFF).sum():,}")

    # --- McCrary Density Test ---
    print("\n=== McCrary Density Test ===")
    mccrary = mccrary_density_test(rd_data["icr"].values, CUTOFF)
    print(f"  Log density diff at ICR=1: {mccrary['log_diff']}")
    print(f"  z = {mccrary['z_stat']}, p = {mccrary['p_value']}")
    print(f"  {'MANIPULATION DETECTED' if mccrary['manipulation'] else 'No manipulation'}")

    # --- RD Estimation ---
    results = []
    outcomes = [("inv_rate_next", "Investment Rate (t+1)"),
                ("survives_2yr", "2-Year Survival")]

    # Bandwidth selection: IK optimal ≈ 2× Silverman rule
    icr_std = rd_data["icr"].std()
    n = len(rd_data)
    ik_bw = 1.06 * icr_std * n**(-0.2) * 2  # rough IK bandwidth
    bandwidths = [ik_bw * 0.5, ik_bw, ik_bw * 1.5]

    for outcome_col, outcome_label in outcomes:
        data = rd_data.dropna(subset=[outcome_col])
        y = data[outcome_col].values
        x = data["icr"].values

        print(f"\n=== RD: {outcome_label} ===")

        # Sharp RD
        for bw in bandwidths:
            for degree in [1, 2]:
                result = local_polynomial_rd(y, x, CUTOFF, bw, degree)
                if "error" not in result:
                    result["outcome"] = outcome_label
                    result["cutoff"] = CUTOFF
                    result["design"] = "sharp"
                    results.append(result)
                    if bw == bandwidths[1] and degree == 1:
                        print(f"  Sharp: τ = {result['tau']:.6f} (SE={result['se']:.6f}, p={result['pvalue']:.4f})")

        # Donut-hole RD (exclude ±0.1 around cutoff)
        donut = 0.1
        donut_mask = np.abs(x - CUTOFF) > donut
        if donut_mask.sum() > 100:
            y_d = y[donut_mask]
            x_d = x[donut_mask]
            result = local_polynomial_rd(y_d, x_d, CUTOFF, bandwidths[1], 1)
            if "error" not in result:
                result["outcome"] = outcome_label
                result["cutoff"] = CUTOFF
                result["design"] = "donut_hole"
                results.append(result)
                print(f"  Donut: τ = {result['tau']:.6f} (SE={result['se']:.6f}, p={result['pvalue']:.4f}, N={result['n_obs']})")

    # --- Placebo Tests ---
    print("\n=== Placebo Tests ===")
    placebo_cutoffs = [0.5, 1.5, 2.0, 3.0]
    for pc in placebo_cutoffs:
        data = rd_data.dropna(subset=["inv_rate_next"])
        result = local_polynomial_rd(data["inv_rate_next"].values, data["icr"].values, pc, ik_bw, 1)
        if "error" not in result:
            sig = "*" if result["pvalue"] < 0.05 else ""
            print(f"  ICR={pc}: τ={result['tau']:.6f}, p={result['pvalue']:.4f} {sig}")
            result["outcome"] = f"placebo_ICR={pc}"
            result["cutoff"] = pc
            results.append(result)

    # --- Bin Means for Visualization ---
    print("\n=== Bin Means ===")
    bins = np.arange(-5, 15, 0.5)
    rd_data["icr_bin"] = pd.cut(rd_data["icr"], bins=bins)
    bin_means = rd_data.groupby("icr_bin", observed=True).agg(
        mean_inv=("inv_rate_next", "mean"),
        mean_survival=("survives_2yr", "mean"),
        n_obs=("cik", "count"),
        icr_midpoint=("icr", "mean"),
    ).reset_index()
    bin_means["icr_bin"] = bin_means["icr_bin"].astype(str)
    bin_means.to_csv(DATA_DIR / "X02_rd_bins.csv", index=False)
    print(f"Saved: X02_rd_bins.csv ({len(bin_means)} bins)")

    # Save results
    results_df = pd.DataFrame(results)
    results_df.to_csv(DATA_DIR / "X02_rd_results.csv", index=False)
    print(f"Saved: X02_rd_results.csv ({len(results_df)} estimates)")

    # McCrary result
    pd.DataFrame([mccrary]).to_csv(DATA_DIR / "X02_mccrary.csv", index=False)


if __name__ == "__main__":
    run()
