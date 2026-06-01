#!/usr/bin/env python3
"""
G05: Formal Shaikh Equalization — within-sector convergence, entry/exit,
turbulence, and capital reallocation with improved proxies.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base.parquet"
EXIT_FILE = Path(__file__).parent.parent / "S12" / "data" / "H01_exit_classification.csv"
MIN_YEAR = 2008


def within_sector_convergence(df: pd.DataFrame) -> pd.DataFrame:
    """Test convergence within each sector separately."""
    df = df.sort_values(["cik", "fiscal_year"])
    df["roa_lag"] = df.groupby("cik")["roa"].shift(1)
    df = df.dropna(subset=["roa", "roa_lag"])

    for col in ["roa", "roa_lag"]:
        lo, hi = df[col].quantile(0.01), df[col].quantile(0.99)
        df[col] = df[col].clip(lo, hi)

    results = []

    # Overall (entity-demeaned)
    demeaned = df.copy()
    for col in ["roa", "roa_lag"]:
        demeaned[col] = demeaned[col] - demeaned.groupby("cik")[col].transform("mean")
    y = demeaned["roa"]
    X = sm.add_constant(demeaned["roa_lag"])
    m = sm.OLS(y, X).fit(cov_type="HC1")
    results.append({"sector": "ALL", "beta_lag": m.params["roa_lag"], "p_value": m.pvalues["roa_lag"],
                     "n_obs": int(m.nobs), "r2": m.rsquared})

    # Per sector
    for sector in df["sector"].unique():
        sub = df[df["sector"] == sector]
        if len(sub) < 200:
            continue
        for col in ["roa", "roa_lag"]:
            sub[col] = sub[col] - sub.groupby("cik")[col].transform("mean")
        y = sub["roa"]
        X = sm.add_constant(sub["roa_lag"])
        try:
            m = sm.OLS(y, X).fit(cov_type="HC1")
            results.append({"sector": sector, "beta_lag": m.params["roa_lag"], "p_value": m.pvalues["roa_lag"],
                             "n_obs": int(m.nobs), "r2": m.rsquared})
        except Exception:
            pass

    return pd.DataFrame(results)


def entry_exit_selection(df: pd.DataFrame) -> pd.DataFrame:
    """Do low-ROA firms exit more? Do entrants have higher ROA?"""
    df = df.copy()
    max_year = df["fiscal_year"].max()

    # Sector-year average ROA
    sector_roa = df.groupby(["sector", "fiscal_year"])["roa"].median().reset_index()
    sector_roa.columns = ["sector", "fiscal_year", "sector_roa"]
    df = df.merge(sector_roa, on=["sector", "fiscal_year"], how="left")
    df["roa_deviation"] = df["roa"] - df["sector_roa"]

    # Exit flag
    firm_exit = df.groupby("cik")["fiscal_year"].max().reset_index()
    firm_exit.columns = ["cik", "last_year"]
    df = df.merge(firm_exit, on="cik", how="left")
    df["exits_next_2yr"] = (df["last_year"] - df["fiscal_year"] <= 1) & (df["last_year"] < max_year - 1)

    # Logit: P(exit) = f(roa_deviation, log_size)
    df["log_size"] = np.log(df["total_assets"].clip(lower=1))
    reg_data = df.dropna(subset=["roa_deviation", "log_size", "exits_next_2yr"])
    reg_data = reg_data[reg_data["total_assets"] > 0]

    for col in ["roa_deviation", "log_size"]:
        lo, hi = reg_data[col].quantile(0.01), reg_data[col].quantile(0.99)
        reg_data[col] = reg_data[col].clip(lo, hi)

    y = reg_data["exits_next_2yr"].astype(int)
    X = sm.add_constant(reg_data[["roa_deviation", "log_size"]])
    try:
        m = sm.Logit(y, X).fit(disp=0)
        results = m.summary2().tables[1].reset_index()
        results.columns = ["variable"] + list(results.columns[1:])
        return results
    except Exception as e:
        return pd.DataFrame({"error": [str(e)]})


def turbulence_test(df: pd.DataFrame) -> pd.DataFrame:
    """Test if sector profit rate deviations oscillate (turbulent equalization)."""
    # Sector profit rates
    sector_yr = df.groupby(["sector", "fiscal_year"]).agg(
        total_oi=("operating_income", "sum"),
        total_ta=("total_assets", "sum"),
    ).reset_index()
    sector_yr["profit_rate"] = sector_yr["total_oi"] / sector_yr["total_ta"].where(sector_yr["total_ta"] > 0)

    # General rate
    gen = df.groupby("fiscal_year").agg(gen_oi=("operating_income", "sum"), gen_ta=("total_assets", "sum")).reset_index()
    gen["general_rate"] = gen["gen_oi"] / gen["gen_ta"]
    sector_yr = sector_yr.merge(gen[["fiscal_year", "general_rate"]], on="fiscal_year")
    sector_yr["deviation"] = sector_yr["profit_rate"] - sector_yr["general_rate"]

    # Autocorrelation of deviations (negative = turbulent oscillation)
    results = []
    for sector in sector_yr["sector"].unique():
        sub = sector_yr[sector_yr["sector"] == sector].sort_values("fiscal_year")
        if len(sub) < 5:
            continue
        dev = sub["deviation"].values
        if len(dev) > 2:
            ac1 = np.corrcoef(dev[:-1], dev[1:])[0, 1]
            # Variance ratio: var(3yr avg) / (var(1yr) / 3) — < 1 means reversion
            if len(dev) >= 6:
                avg3 = pd.Series(dev).rolling(3).mean().dropna().values
                vr = np.var(avg3) / (np.var(dev) / 3) if np.var(dev) > 0 else np.nan
            else:
                vr = np.nan
            results.append({
                "sector": sector,
                "autocorrelation": round(ac1, 3),
                "turbulent": ac1 < 0,
                "variance_ratio": round(vr, 3) if pd.notna(vr) else np.nan,
                "mean_reversion": vr < 1 if pd.notna(vr) else None,
                "mean_deviation": round(sub["deviation"].mean(), 4),
                "std_deviation": round(sub["deviation"].std(), 4),
            })

    return pd.DataFrame(results)


def capital_reallocation_improved(df: pd.DataFrame) -> dict:
    """Re-test capital flows using AEC vs general rate (not WACC)."""
    sector_yr = df.groupby(["sector", "fiscal_year"]).agg(
        total_oi=("operating_income", "sum"),
        total_ta=("total_assets", "sum"),
        total_capex=("capital_expenditures", lambda x: x.abs().sum()),
        n_firms=("cik", "nunique"),
    ).reset_index()
    sector_yr["aec"] = sector_yr["total_oi"] / sector_yr["total_ta"].where(sector_yr["total_ta"] > 0)

    gen = df.groupby("fiscal_year").agg(gen_oi=("operating_income", "sum"), gen_ta=("total_assets", "sum")).reset_index()
    gen["general_rate"] = gen["gen_oi"] / gen["gen_ta"]
    sector_yr = sector_yr.merge(gen[["fiscal_year", "general_rate"]], on="fiscal_year")
    sector_yr["deviation"] = sector_yr["aec"] - sector_yr["general_rate"]

    sector_yr = sector_yr.sort_values(["sector", "fiscal_year"])
    sector_yr["asset_growth"] = sector_yr.groupby("sector")["total_ta"].pct_change()
    sector_yr["inv_growth"] = sector_yr.groupby("sector")["total_capex"].pct_change()
    sector_yr["dev_lag"] = sector_yr.groupby("sector")["deviation"].shift(1)

    # Regression: asset growth on lagged deviation from general rate
    clean = sector_yr.dropna(subset=["asset_growth", "dev_lag"])
    clean = clean[clean["asset_growth"].between(-0.5, 1.0) & clean["dev_lag"].between(-0.3, 0.3)]

    results = {}
    if len(clean) > 20:
        y = clean["asset_growth"]
        X = sm.add_constant(clean["dev_lag"])
        m = sm.OLS(y, X).fit(cov_type="HC1")
        results["asset_growth_beta"] = m.params["dev_lag"]
        results["asset_growth_pval"] = m.pvalues["dev_lag"]
        results["asset_growth_n"] = int(m.nobs)

    # Investment growth on lagged deviation
    clean2 = sector_yr.dropna(subset=["inv_growth", "dev_lag"])
    clean2 = clean2[clean2["inv_growth"].between(-0.8, 2.0)]
    if len(clean2) > 20:
        y = clean2["inv_growth"]
        X = sm.add_constant(clean2["dev_lag"])
        m2 = sm.OLS(y, X).fit(cov_type="HC1")
        results["inv_growth_beta"] = m2.params["dev_lag"]
        results["inv_growth_pval"] = m2.pvalues["dev_lag"]
        results["inv_growth_n"] = int(m2.nobs)

    return results


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    df = df[(df["fiscal_year"] >= MIN_YEAR) & (df["sector"] != "Unknown")].copy()
    df = df.dropna(subset=["roa", "total_assets"])
    df = df[df["total_assets"] > 0]
    print(f"Loaded {len(df):,} records")

    # 1. Within-sector convergence
    print("\n1. Within-Sector Convergence ...")
    conv = within_sector_convergence(df)
    conv.to_csv(DATA_DIR / "G05_within_sector.csv", index=False)
    print(f"  Overall: beta={conv.iloc[0]['beta_lag']:.4f}, p={conv.iloc[0]['p_value']:.6f}")
    fast = conv[conv["beta_lag"] < 0.1].sort_values("beta_lag")
    slow = conv[conv["beta_lag"] > 0.2]
    print(f"  Fast convergence (beta < 0.1): {len(fast)} sectors")
    print(f"  Slow convergence (beta > 0.2): {len(slow)} sectors")

    # 2. Entry/exit selection
    print("\n2. Entry/Exit Selection ...")
    exit_results = entry_exit_selection(df)
    exit_results.to_csv(DATA_DIR / "G05_entry_exit.csv", index=False)
    if "variable" in exit_results.columns:
        for _, row in exit_results.iterrows():
            print(f"  {row['variable']}: coef={row.get('Coef.', 'N/A')}, p={row.get('P>|z|', 'N/A')}")

    # 3. Turbulence
    print("\n3. Turbulent Equalization ...")
    turb = turbulence_test(df)
    turb.to_csv(DATA_DIR / "G05_turbulence.csv", index=False)
    n_turb = turb["turbulent"].sum()
    print(f"  {n_turb}/{len(turb)} sectors show turbulent oscillation (AC < 0)")
    for _, row in turb.sort_values("autocorrelation").iterrows():
        t_flag = "TURBULENT" if row["turbulent"] else "persistent"
        print(f"    {row['sector']:30s}  AC={row['autocorrelation']:+.3f}  {t_flag}")

    # 4. Capital reallocation (improved)
    print("\n4. Capital Reallocation (vs general rate, not WACC) ...")
    realloc = capital_reallocation_improved(df)
    if realloc:
        for k, v in realloc.items():
            print(f"  {k}: {v}")
        if realloc.get("asset_growth_pval", 1) < 0.05:
            print("  CONFIRMED: Capital flows toward sectors with above-average profit rates")
        elif realloc.get("inv_growth_pval", 1) < 0.05:
            print("  CONFIRMED via investment channel: Investment flows toward high-return sectors")
        else:
            print("  NOT CONFIRMED at 5% level with either proxy")

    # Save combined results
    summary = {
        "convergence_beta": conv.iloc[0]["beta_lag"],
        "convergence_p": conv.iloc[0]["p_value"],
        "n_turbulent_sectors": int(n_turb),
        "n_total_sectors": len(turb),
        **realloc,
    }
    pd.DataFrame([summary]).to_csv(DATA_DIR / "G05_shaikh_formal.csv", index=False)
    print(f"\nSaved all G05 outputs to {DATA_DIR}")


if __name__ == "__main__":
    run()
