#!/usr/bin/env python3
"""
L03: Union density × profit share — Kalecki class-struggle test.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
import os
DATA_ROOT = Path(os.environ.get("DATA_ROOT", "data"))

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base_clean.parquet"
FRED_DIR = DATA_ROOT / "FRED/data"
MIN_YEAR = 2008

SIC2_UNION_PROXY = {
    20: 20, 21: 15, 22: 10, 23: 8, 24: 8, 25: 8, 26: 15, 27: 10, 28: 5,
    29: 12, 30: 12, 31: 8, 32: 12, 33: 20, 34: 15, 35: 12, 36: 10, 37: 18,
    38: 5, 39: 8, 40: 40, 41: 35, 42: 25, 44: 30, 45: 35, 48: 20,
    49: 25, 50: 5, 51: 5, 52: 8, 53: 8, 54: 15, 55: 5, 56: 5,
    58: 3, 59: 5, 60: 2, 61: 2, 62: 2, 63: 2, 65: 2, 67: 1,
    70: 10, 72: 5, 73: 3, 75: 8, 78: 10, 79: 8, 80: 12, 82: 35, 87: 3,
}


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    df = df[df["fiscal_year"] >= MIN_YEAR].copy()
    df = df.dropna(subset=["total_assets", "revenue", "sic_2digit"])
    df = df[(df["total_assets"] > 0) & (df["revenue"] > 0)]
    print(f"Loaded {len(df):,} rows")

    df["sic_2digit_int"] = df["sic_2digit"].fillna(0).astype(int)
    df["union_density"] = df["sic_2digit_int"].map(SIC2_UNION_PROXY).fillna(5) / 100
    df["profit_share"] = 1 - (df["sga_expense"].fillna(0) / df["revenue"])
    df["log_assets"] = np.log(df["total_assets"].clip(lower=1))

    for col in ["profit_share", "operating_margin"]:
        if col in df.columns:
            lo, hi = df[col].dropna().quantile(0.01), df[col].dropna().quantile(0.99)
            df[col] = df[col].clip(lo, hi)

    # Regressions
    results = []
    for outcome, label in [("profit_share", "Profit Share"), ("operating_margin", "Markup")]:
        data = df.dropna(subset=[outcome, "union_density", "log_assets"])
        if len(data) < 1000:
            continue
        year_fe = pd.get_dummies(data["fiscal_year"], prefix="yr", drop_first=True).astype(float)
        X = pd.concat([data[["union_density", "log_assets"]].reset_index(drop=True),
                        year_fe.reset_index(drop=True)], axis=1)
        X = sm.add_constant(X)
        m = sm.OLS(data[outcome].reset_index(drop=True), X).fit(cov_type="HC1")
        b = m.params["union_density"]
        p = m.pvalues["union_density"]
        results.append({"outcome": label, "beta_union": round(b, 6), "pvalue": round(p, 4), "n_obs": int(m.nobs)})
        direction = "compresses" if b < 0 else "increases"
        print(f"  {label}: β(union)={b:.6f} (p={p:.4f}) → unions {direction} {label.lower()}")

    # SGA/revenue (labor cost share)
    df["labor_cost_share"] = df["sga_expense"].fillna(0) / df["revenue"]
    data = df.dropna(subset=["labor_cost_share", "union_density", "log_assets"])
    lo, hi = data["labor_cost_share"].quantile(0.01), data["labor_cost_share"].quantile(0.99)
    data["labor_cost_share"] = data["labor_cost_share"].clip(lo, hi)
    X = sm.add_constant(data[["union_density", "log_assets"]])
    m = sm.OLS(data["labor_cost_share"], X).fit(cov_type="HC1")
    print(f"  Labor cost share: β(union)={m.params['union_density']:.6f} (p={m.pvalues['union_density']:.4f})")
    results.append({"outcome": "Labor Cost Share", "beta_union": round(m.params["union_density"], 6),
                     "pvalue": round(m.pvalues["union_density"], 4), "n_obs": int(m.nobs)})

    pd.DataFrame(results).to_csv(DATA_DIR / "union_regression.csv", index=False)
    df[["cik", "fiscal_year", "sic_2digit_int", "union_density", "profit_share"]].to_csv(
        DATA_DIR / "union_profit_share.csv", index=False)
    print(f"\nSaved: union_regression.csv, union_profit_share.csv")


if __name__ == "__main__":
    run()
