#!/usr/bin/env python3
"""
L04: Political connections index — industry classification + firm characteristics.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base_clean.parquet"
MIN_YEAR = 2008

POLITICAL_SENSITIVITY = {
    "high": {3760, 3761, 3769, 3795, 3812, 2830, 2834, 2835, 2836, 6020, 6021,
             1311, 1381, 2111, 4911, 4922, 4931},
    "medium": {4812, 4813, 4512, 6311, 6321, 6331, 3721, 3724},
}


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    df = df[df["fiscal_year"] >= MIN_YEAR].copy()
    df = df.dropna(subset=["total_assets", "sic_code"])
    df = df[df["total_assets"] > 0]
    print(f"Loaded {len(df):,} rows")

    sic = df["sic_code"].astype(int)
    df["pol_sensitivity"] = 0.0
    df.loc[sic.isin(POLITICAL_SENSITIVITY["high"]), "pol_sensitivity"] = 1.0
    df.loc[sic.isin(POLITICAL_SENSITIVITY["medium"]), "pol_sensitivity"] = 0.5

    # Size proxy (larger = more connected)
    df["size_rank"] = df.groupby("fiscal_year")["total_assets"].rank(pct=True)

    # S&P 500 proxy
    df["large_firm"] = (df["size_rank"] > 0.95).astype(float)

    # Composite index
    df["political_connections"] = (
        0.4 * df["pol_sensitivity"] +
        0.4 * df["size_rank"] +
        0.2 * df["large_firm"]
    )

    print(f"Political connections index: median={df['political_connections'].median():.3f}, mean={df['political_connections'].mean():.3f}")

    df["log_assets"] = np.log(df["total_assets"].clip(lower=1))
    results = []

    # ETR regression
    if "effective_tax_rate" in df.columns:
        etr_data = df.dropna(subset=["effective_tax_rate", "political_connections", "log_assets"])
        etr_data = etr_data[(etr_data["effective_tax_rate"] > 0) & (etr_data["effective_tax_rate"] < 0.5)]
        if len(etr_data) > 500:
            X = sm.add_constant(etr_data[["political_connections", "log_assets"]])
            m = sm.OLS(etr_data["effective_tax_rate"], X).fit(cov_type="HC1")
            print(f"\n  ETR: β(connections)={m.params['political_connections']:.6f} (p={m.pvalues['political_connections']:.4f})")
            results.append({"outcome": "ETR", "beta": round(m.params["political_connections"], 6),
                             "pvalue": round(m.pvalues["political_connections"], 4)})

    # Survival
    df["exits_next_2yr"] = df.groupby("cik")["fiscal_year"].transform("max") - df["fiscal_year"] <= 1
    df["exits_next_2yr"] = df["exits_next_2yr"] & (df.groupby("cik")["fiscal_year"].transform("max") < df["fiscal_year"].max() - 1)
    surv_data = df.dropna(subset=["political_connections", "roa", "log_assets"])
    if len(surv_data) > 1000:
        X = sm.add_constant(surv_data[["political_connections", "roa", "log_assets"]])
        try:
            m = sm.Logit(surv_data["exits_next_2yr"].astype(float), X).fit(disp=0)
            print(f"  Survival: β(connections)={m.params['political_connections']:.6f} (p={m.pvalues['political_connections']:.4f})")
            print(f"    OR={np.exp(m.params['political_connections']):.3f}")
            results.append({"outcome": "Exit_2yr", "beta": round(m.params["political_connections"], 6),
                             "pvalue": round(m.pvalues["political_connections"], 4)})
        except Exception as e:
            print(f"  Survival logit error: {e}")

    df[["cik", "fiscal_year", "pol_sensitivity", "political_connections", "sector"]].to_csv(
        DATA_DIR / "political_connections.csv", index=False)
    if results:
        pd.DataFrame(results).to_csv(DATA_DIR / "political_connections_results.csv", index=False)
    print(f"\nSaved: political_connections.csv ({len(df):,} rows)")


if __name__ == "__main__":
    run()
