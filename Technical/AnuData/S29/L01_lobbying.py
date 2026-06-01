#!/usr/bin/env python3
"""
L01: Lobbying proxy — political sector classification + SGA-based proxy.

Without OpenSecrets bulk data, constructs political exposure index from
industry classification and firm characteristics.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base_clean.parquet"
MIN_YEAR = 2008

POLITICAL_SIC = {
    "high": [3760, 3761, 3769, 3795, 3812, 2830, 2834, 2835, 2836, 6020, 6021, 6022,
             1311, 1381, 2111, 4911, 4922, 4923, 4924, 4931, 4941],
    "medium": [4812, 4813, 4512, 4522, 6311, 6321, 6324, 6331, 6399,
               3721, 3724, 3728, 3761, 3764, 3769],
}


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    df = df[df["fiscal_year"] >= MIN_YEAR].copy()
    df = df.dropna(subset=["total_assets", "sic_code"])
    df = df[df["total_assets"] > 0]
    print(f"Loaded {len(df):,} rows")

    sic = df["sic_code"].astype(int)
    df["political_sector"] = "low"
    df.loc[sic.isin(POLITICAL_SIC["high"]), "political_sector"] = "high"
    df.loc[sic.isin(POLITICAL_SIC["medium"]), "political_sector"] = "medium"

    pol_counts = df["political_sector"].value_counts()
    for level, n in pol_counts.items():
        print(f"  {level}: {n:,} ({n/len(df)*100:.1f}%)")

    # Political connection index
    df["is_sp500"] = df["ticker"].notna() & (df["total_assets"] > df["total_assets"].quantile(0.9))
    df["log_sga_rev"] = np.log((df["sga_expense"].fillna(0) + 1) / (df["revenue"].fillna(1).clip(lower=1)))

    pol_score = {"high": 1.0, "medium": 0.5, "low": 0.0}
    df["political_index"] = (
        0.5 * df["political_sector"].map(pol_score) +
        0.3 * df["log_sga_rev"].clip(-5, 0).rank(pct=True) +
        0.2 * df["is_sp500"].astype(float)
    )

    # Regressions
    df["log_assets"] = np.log(df["total_assets"].clip(lower=1))
    for col in ["operating_margin", "roa"]:
        lo, hi = df[col].dropna().quantile(0.01), df[col].dropna().quantile(0.99)
        df[col] = df[col].clip(lo, hi)

    results = []
    for outcome in ["operating_margin", "roa"]:
        data = df.dropna(subset=[outcome, "political_index", "log_assets"])
        if len(data) < 500:
            continue
        year_fe = pd.get_dummies(data["fiscal_year"], prefix="yr", drop_first=True).astype(float)
        X = pd.concat([data[["political_index", "log_assets"]].reset_index(drop=True),
                        year_fe.reset_index(drop=True)], axis=1)
        X = sm.add_constant(X)
        m = sm.OLS(data[outcome].reset_index(drop=True), X).fit(cov_type="HC1")
        b = m.params["political_index"]
        p = m.pvalues["political_index"]
        results.append({"outcome": outcome, "beta_political": round(b, 6), "pvalue": round(p, 4),
                         "n_obs": int(m.nobs), "r2": round(m.rsquared, 4)})
        print(f"\n  {outcome}: β(political_index)={b:.6f} (p={p:.4f})")

    # ETR regression
    if "effective_tax_rate" in df.columns:
        etr_data = df.dropna(subset=["effective_tax_rate", "political_index", "log_assets"])
        etr_data = etr_data[(etr_data["effective_tax_rate"] > 0) & (etr_data["effective_tax_rate"] < 0.6)]
        if len(etr_data) > 500:
            X = sm.add_constant(etr_data[["political_index", "log_assets"]])
            m = sm.OLS(etr_data["effective_tax_rate"], X).fit(cov_type="HC1")
            print(f"\n  ETR: β(political_index)={m.params['political_index']:.6f} (p={m.pvalues['political_index']:.4f})")
            results.append({"outcome": "ETR", "beta_political": round(m.params["political_index"], 6),
                             "pvalue": round(m.pvalues["political_index"], 4), "n_obs": int(m.nobs)})

    pd.DataFrame(results).to_csv(DATA_DIR / "lobbying_summary.csv", index=False)
    df[["cik", "fiscal_year", "political_sector", "political_index"]].to_csv(
        DATA_DIR / "lobbying_panel.csv", index=False)
    print(f"\nSaved: lobbying_panel.csv ({len(df):,} rows), lobbying_summary.csv")


if __name__ == "__main__":
    run()
