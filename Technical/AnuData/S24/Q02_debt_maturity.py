#!/usr/bin/env python3
"""
Q02: Debt maturity structure + rollover risk.

Decomposes debt into short vs long-term, computes rollover risk index,
tests whether maturity mismatch predicts Minsky category transitions.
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
    df = df.dropna(subset=["total_assets"])
    df = df[df["total_assets"] > 0]
    print(f"Loaded {len(df):,} rows")

    # Compute maturity metrics
    ap = df["accounts_payable"].fillna(0)
    cl = df["current_liabilities"].fillna(0)
    ltd = df["long_term_debt"].fillna(0)
    ta = df["total_assets"]
    ca = df["current_assets"].fillna(0)
    ie = df["interest_expense"].fillna(0)
    oi = df["operating_income"].fillna(0)
    ocf = df["operating_cash_flow"].fillna(0)

    df["short_term_debt"] = (cl - ap).clip(lower=0)
    total_debt = ltd + df["short_term_debt"]
    df["long_term_ratio"] = np.where(total_debt > 0, ltd / total_debt, np.nan)
    df["rollover_exposure"] = df["short_term_debt"] / ta
    df["icr"] = np.where(ie > 0, oi / ie, np.nan)
    df["maturity_mismatch"] = (cl / ca.where(ca > 0)) * (ltd / ta)

    # Rollover risk index (0-1 composite)
    icr_risk = (df["icr"] < 2).astype(float) * 0.3
    ocf_risk = (ocf < 0).astype(float) * 0.2
    short_risk = (df["rollover_exposure"].clip(0, 0.5) / 0.5) * 0.3
    mismatch_risk = df["maturity_mismatch"].clip(0, 2) / 2 * 0.2
    df["rollover_risk_index"] = (icr_risk + ocf_risk + short_risk + mismatch_risk).clip(0, 1)

    print(f"\nMaturity metrics coverage:")
    for col in ["long_term_ratio", "rollover_exposure", "icr", "rollover_risk_index"]:
        n = df[col].notna().sum()
        print(f"  {col}: {n:,} ({n/len(df)*100:.1f}%)")

    # Sector patterns
    print("\nMaturity structure by sector:")
    sector_mat = df.groupby("sector").agg(
        median_lt_ratio=("long_term_ratio", "median"),
        median_rollover=("rollover_exposure", "median"),
        median_icr=("icr", "median"),
        median_risk=("rollover_risk_index", "median"),
    ).sort_values("median_lt_ratio")

    for sector, row in sector_mat.iterrows():
        print(f"  {sector[:30]:30s}: LT%={row['median_lt_ratio']:.2f}, rollover={row['median_rollover']:.3f}, ICR={row['median_icr']:.1f}")

    # --- Minsky transition prediction ---
    print("\n=== Minsky Transition Prediction ===")
    # Classify Minsky
    has_debt = ie > 0
    df["minsky"] = "na"
    df.loc[has_debt & (oi >= ie) & (ocf >= ie + cl), "minsky"] = "hedge"
    df.loc[has_debt & (oi >= ie) & (ocf < ie + cl), "minsky"] = "speculative"
    df.loc[has_debt & (oi < ie), "minsky"] = "ponzi"

    df = df.sort_values(["cik", "fiscal_year"])
    df["minsky_next"] = df.groupby("cik")["minsky"].shift(-1)

    # Downgrade = transition to worse category
    minsky_rank = {"hedge": 0, "speculative": 1, "ponzi": 2}
    df["minsky_rank"] = df["minsky"].map(minsky_rank)
    df["minsky_rank_next"] = df["minsky_next"].map(minsky_rank)
    df["downgrade"] = (df["minsky_rank_next"] > df["minsky_rank"]).astype(float)

    transition_data = df.dropna(subset=["downgrade", "rollover_risk_index", "icr"])
    transition_data = transition_data[transition_data["minsky"].isin(["hedge", "speculative"])]

    if len(transition_data) > 500:
        transition_data["log_assets"] = np.log(transition_data["total_assets"].clip(lower=1))
        X = sm.add_constant(transition_data[["rollover_risk_index", "log_assets"]])
        try:
            logit = sm.Logit(transition_data["downgrade"], X).fit(disp=0)
            print(f"  β(rollover_risk) = {logit.params['rollover_risk_index']:.4f} (p={logit.pvalues['rollover_risk_index']:.4f})")
            print(f"  Odds ratio: {np.exp(logit.params['rollover_risk_index']):.2f}")
            print(f"  N obs: {int(logit.nobs):,}, downgrade rate: {transition_data['downgrade'].mean():.3f}")
        except Exception as e:
            print(f"  Logit error: {e}")

    # Rate sensitivity
    print("\n=== Rate Sensitivity by Maturity ===")
    rate_data = df.dropna(subset=["rollover_exposure", "fed_funds_rate", "roa"])
    if len(rate_data) > 1000:
        rate_data["high_rollover"] = rate_data["rollover_exposure"] > rate_data["rollover_exposure"].median()
        rate_data["rollover_x_rate"] = rate_data["rollover_exposure"] * rate_data["fed_funds_rate"]

        X = sm.add_constant(rate_data[["rollover_exposure", "fed_funds_rate", "rollover_x_rate"]])
        model = sm.OLS(rate_data["roa"], X).fit(cov_type="HC1")
        print(f"  β(rollover × rate) = {model.params['rollover_x_rate']:.6f} (p={model.pvalues['rollover_x_rate']:.4f})")
        if model.params["rollover_x_rate"] < 0 and model.pvalues["rollover_x_rate"] < 0.05:
            print(f"  → CONFIRMED: short-maturity firms more rate-sensitive")

    # Save
    output_cols = ["cik", "fiscal_year", "short_term_debt", "long_term_ratio",
                   "rollover_exposure", "icr", "maturity_mismatch", "rollover_risk_index",
                   "minsky", "sector"]
    result = df[output_cols]
    result.to_csv(DATA_DIR / "Q02_debt_maturity.csv", index=False)
    print(f"\nSaved: Q02_debt_maturity.csv ({len(result):,} rows)")

    risk_summary = sector_mat.reset_index()
    risk_summary.to_csv(DATA_DIR / "Q02_rollover_risk.csv", index=False)
    print(f"Saved: Q02_rollover_risk.csv")


if __name__ == "__main__":
    run()
