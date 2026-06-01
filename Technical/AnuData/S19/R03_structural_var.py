#!/usr/bin/env python3
"""
R03: Structural VAR — profit rate → investment → leverage feedback loops.

4-variable VAR(2): [profit_rate, investment_rate, leverage, fed_funds]
Cholesky identification. IRFs, FEVD, Granger causality.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.api import VAR
from statsmodels.tsa.stattools import grangercausalitytests

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base_clean.parquet"
FRED_MACRO = Path(__file__).parent.parent / "S01" / "data" / "fred_macro.parquet"
MIN_YEAR = 2000


def build_aggregate_series(df: pd.DataFrame, fred: pd.DataFrame) -> pd.DataFrame:
    """Construct annual aggregate time series from panel."""
    results = []
    for year, grp in df.groupby("fiscal_year"):
        ta = grp["total_assets"].fillna(0)
        total_ta = ta.sum()
        if total_ta == 0:
            continue

        w = ta / total_ta

        # Profit rate (asset-weighted ROA)
        roa_vals = grp["roa"].fillna(0)
        profit_rate = (roa_vals * w).sum()

        # Investment rate
        capex = grp["capital_expenditures"].fillna(0).abs()
        inv_rate = capex.sum() / total_ta

        # Leverage (aggregate D/E)
        total_debt = grp["total_liabilities"].fillna(0).sum()
        total_eq = grp["stockholders_equity"].fillna(grp["total_assets"] - grp["total_liabilities"]).fillna(0).sum()
        leverage = total_debt / total_eq if total_eq > 0 else np.nan

        # Buyback rate
        buybacks = grp["buyback_amount"].fillna(0).abs().sum()
        profits = grp["net_income"].fillna(0).sum()
        buyback_rate = buybacks / profits if profits > 0 else 0

        # Zombie share
        ie = grp["interest_expense"].fillna(0)
        oi = grp["operating_income"].fillna(0)
        has_debt = ie > 0
        zombie = has_debt & (oi < ie)
        zombie_share = zombie.sum() / has_debt.sum() if has_debt.sum() > 0 else 0

        results.append({
            "fiscal_year": year,
            "profit_rate": profit_rate,
            "investment_rate": inv_rate,
            "leverage": leverage,
            "buyback_rate": buyback_rate,
            "zombie_share": zombie_share,
            "n_firms": grp["cik"].nunique(),
        })

    agg = pd.DataFrame(results)

    # Merge FRED macro
    if not fred.empty:
        if "year" in fred.columns:
            fred = fred.rename(columns={"year": "fiscal_year"})
        if "fiscal_year" not in fred.columns and "date" in fred.columns:
            fred["fiscal_year"] = pd.to_datetime(fred["date"]).dt.year
            fred = fred.groupby("fiscal_year").mean(numeric_only=True).reset_index()

        for col in ["fed_funds_rate", "FEDFUNDS", "DFF"]:
            if col in fred.columns:
                ff = fred[["fiscal_year", col]].dropna().drop_duplicates("fiscal_year")
                ff.columns = ["fiscal_year", "fed_funds"]
                agg = agg.merge(ff, on="fiscal_year", how="left")
                break
        else:
            agg["fed_funds"] = np.nan

    return agg


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    df = df[df["fiscal_year"] >= MIN_YEAR]
    print(f"Loaded {len(df):,} records")

    # Load FRED
    fred = pd.DataFrame()
    if FRED_MACRO.exists():
        fred = pd.read_parquet(FRED_MACRO)

    # Build aggregate series
    agg = build_aggregate_series(df, fred)
    agg = agg.sort_values("fiscal_year").reset_index(drop=True)
    print(f"\nAggregate series: {len(agg)} years ({agg['fiscal_year'].min()}-{agg['fiscal_year'].max()})")

    # VAR variables
    var_cols = ["profit_rate", "investment_rate", "leverage"]
    if "fed_funds" in agg.columns and agg["fed_funds"].notna().sum() > 10:
        var_cols.append("fed_funds")

    var_data = agg[var_cols].dropna()
    print(f"VAR sample: {len(var_data)} observations, {len(var_cols)} variables")

    if len(var_data) < 10:
        print("ERROR: Insufficient observations for VAR")
        return

    # --- Estimate VAR ---
    print("\n=== VAR Estimation ===")
    model = VAR(var_data)

    # Select lag order
    max_lag = max(1, min(3, (len(var_data) - len(var_cols)) // (len(var_cols) + 1) - 1))
    lag_order = model.select_order(maxlags=max_lag)
    print(f"Lag order selection:")
    print(f"  AIC: {lag_order.aic}")
    print(f"  BIC: {lag_order.bic}")

    optimal_lag = max(1, min(lag_order.aic, 3))
    results = model.fit(optimal_lag)
    print(f"\nUsing {optimal_lag} lags")
    print(results.summary())

    # --- Impulse Response Functions ---
    print("\n=== Impulse Response Functions (10 periods) ===")
    irf = results.irf(10)

    irf_data = []
    for i, response_var in enumerate(var_cols):
        for j, impulse_var in enumerate(var_cols):
            for h in range(11):
                irf_data.append({
                    "impulse": impulse_var,
                    "response": response_var,
                    "horizon": h,
                    "irf": round(irf.irfs[h, i, j], 6),
                    "lower": round(irf.ci[h, i, j, 0], 6) if hasattr(irf, "ci") else np.nan,
                    "upper": round(irf.ci[h, i, j, 1], 6) if hasattr(irf, "ci") else np.nan,
                })

    irf_df = pd.DataFrame(irf_data)
    irf_df.to_csv(DATA_DIR / "R03_var_irf.csv", index=False)
    print(f"Saved: {DATA_DIR / 'R03_var_irf.csv'}")

    # Key IRFs
    for impulse in var_cols[:2]:
        for response in var_cols[:2]:
            if impulse != response:
                row = irf_df[(irf_df["impulse"] == impulse) & (irf_df["response"] == response) & (irf_df["horizon"] == 1)]
                if not row.empty:
                    print(f"  {impulse} → {response} (1yr): {row.iloc[0]['irf']:.4f}")

    # --- Forecast Error Variance Decomposition ---
    print("\n=== Variance Decomposition (10 periods) ===")
    fevd = results.fevd(10)

    fevd_data = []
    for i, var in enumerate(var_cols):
        decomp = fevd.decomp[i]
        for h in range(len(decomp)):
            row = {"variable": var, "horizon": h + 1}
            for j, source in enumerate(var_cols):
                row[f"pct_{source}"] = round(decomp[h, j] * 100, 1)
            fevd_data.append(row)

    fevd_df = pd.DataFrame(fevd_data)
    fevd_df.to_csv(DATA_DIR / "R03_variance_decomposition.csv", index=False)
    print(f"Saved: {DATA_DIR / 'R03_variance_decomposition.csv'}")

    # Print 10-year FEVD for investment
    inv_fevd = fevd_df[(fevd_df["variable"] == "investment_rate") & (fevd_df["horizon"] == 10)]
    if not inv_fevd.empty:
        print(f"\n  Investment rate variance at 10yr horizon:")
        for col in [c for c in inv_fevd.columns if c.startswith("pct_")]:
            print(f"    {col.replace('pct_', '')}: {inv_fevd.iloc[0][col]:.1f}%")

    # --- Granger Causality ---
    print("\n=== Granger Causality Tests ===")
    granger_results = []
    for cause in var_cols:
        for effect in var_cols:
            if cause == effect:
                continue
            try:
                test = grangercausalitytests(
                    var_data[[effect, cause]].dropna(),
                    maxlag=min(3, len(var_data) // 4),
                    verbose=False,
                )
                best_lag = min(test.keys())
                f_stat = test[best_lag][0]["ssr_ftest"][0]
                p_val = test[best_lag][0]["ssr_ftest"][1]
                granger_results.append({
                    "cause": cause,
                    "effect": effect,
                    "f_stat": round(f_stat, 3),
                    "p_value": round(p_val, 4),
                    "significant": p_val < 0.05,
                })
                sig = "*" if p_val < 0.05 else " "
                print(f"  {cause:20s} → {effect:20s}: F={f_stat:.2f}, p={p_val:.3f} {sig}")
            except Exception:
                pass

    if granger_results:
        granger_df = pd.DataFrame(granger_results)
        granger_df.to_csv(DATA_DIR / "R03_granger_causality.csv", index=False)

    # Save aggregate series for reference
    agg.to_csv(DATA_DIR / "R03_aggregate_series.csv", index=False)
    print(f"\nSaved aggregate series: {DATA_DIR / 'R03_aggregate_series.csv'}")


if __name__ == "__main__":
    run()
