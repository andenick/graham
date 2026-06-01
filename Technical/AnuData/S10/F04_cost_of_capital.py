#!/usr/bin/env python3
"""
F04: Weighted Average Cost of Capital (WACC).

Estimates cost of equity (CAPM with annual β), cost of debt (implied from
interest/debt), and WACC. Compares WACC to ROA for value creation analysis.
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base.parquet"
DEBT_FILE = DATA_DIR / "F03_firm_debt.csv"
MIN_YEAR = 2008
MARKET_RETURN = 0.10
ERP_DEFAULT = 0.06


def estimate_betas(df: pd.DataFrame) -> pd.DataFrame:
    """Estimate firm-level β from annual stock returns vs market."""
    df = df.sort_values(["cik", "fiscal_year"])
    df["annual_return"] = df.groupby("cik")["close_price"].pct_change()

    # Market return proxy: asset-weighted average return of all firms with prices
    market = df.dropna(subset=["annual_return", "total_assets"]).copy()
    mkt_ret = market.groupby("fiscal_year").apply(
        lambda g: np.average(g["annual_return"].clip(-0.9, 5),
                             weights=g["total_assets"].clip(lower=1))
    )
    mkt_ret.name = "market_return"
    df = df.merge(mkt_ret.reset_index(), on="fiscal_year", how="left")

    # Rolling 5-year β per firm
    betas = []
    for cik, grp in df.dropna(subset=["annual_return", "market_return"]).groupby("cik"):
        grp = grp.sort_values("fiscal_year")
        if len(grp) < 3:
            continue
        for i in range(len(grp)):
            window = grp.iloc[max(0, i - 4):i + 1]
            if len(window) < 3:
                continue
            cov = window[["annual_return", "market_return"]].cov()
            var_m = cov.loc["market_return", "market_return"]
            if var_m > 0:
                beta = cov.loc["annual_return", "market_return"] / var_m
                betas.append({
                    "cik": cik,
                    "fiscal_year": grp.iloc[i]["fiscal_year"],
                    "beta": np.clip(beta, -1, 5),
                })

    beta_df = pd.DataFrame(betas)

    # Sector average β as fallback
    if not beta_df.empty:
        sector_map = df[["cik", "sector"]].drop_duplicates(subset=["cik"])
        beta_df = beta_df.merge(sector_map, on="cik", how="left")
        sector_beta = beta_df.groupby(["sector", "fiscal_year"])["beta"].median().reset_index()
        sector_beta.columns = ["sector", "fiscal_year", "sector_beta"]
    else:
        sector_beta = pd.DataFrame(columns=["sector", "fiscal_year", "sector_beta"])

    return beta_df, sector_beta


def compute_wacc(df: pd.DataFrame, beta_df: pd.DataFrame, sector_beta: pd.DataFrame) -> pd.DataFrame:
    df = df[df["fiscal_year"] >= MIN_YEAR].copy()

    # Cost of debt (implied)
    total_debt = df["long_term_debt"].fillna(0) + df["current_liabilities"].fillna(0)
    total_debt = total_debt.where(total_debt > 0, df["total_liabilities"])
    df["implied_rd"] = df["interest_expense"] / total_debt.where(total_debt > 0)
    df.loc[(df["implied_rd"] > 0.30) | (df["implied_rd"] < 0), "implied_rd"] = np.nan

    # Tax rate
    tax_rate = df["effective_tax_rate"].fillna(
        (df["income_tax_expense"] / df["income_before_tax"]).clip(0, 0.5)
    ).fillna(0.21)
    df["after_tax_rd"] = df["implied_rd"] * (1 - tax_rate)

    # Market cap
    shares = df["shares_out_bs"].fillna(df["shares_outstanding"])
    df["market_cap"] = df["close_price"] * shares
    df["equity_value"] = df["market_cap"].fillna(df["stockholders_equity"].clip(lower=0))
    df["debt_value"] = total_debt
    df["total_value"] = df["equity_value"] + df["debt_value"]

    # Merge β
    df = df.merge(beta_df[["cik", "fiscal_year", "beta"]], on=["cik", "fiscal_year"], how="left")
    df = df.merge(sector_beta, on=["sector", "fiscal_year"], how="left")
    df["beta_final"] = df["beta"].fillna(df["sector_beta"]).fillna(1.0)

    # Cost of equity (CAPM)
    rf = df["fed_funds_rate"] / 100
    df["cost_of_equity"] = rf + df["beta_final"] * ERP_DEFAULT

    # WACC
    eq_weight = df["equity_value"] / df["total_value"].where(df["total_value"] > 0)
    debt_weight = df["debt_value"] / df["total_value"].where(df["total_value"] > 0)
    df["wacc"] = (
        eq_weight * df["cost_of_equity"] +
        debt_weight * df["after_tax_rd"].fillna(0)
    )

    # Value creation
    df["roa_minus_wacc"] = df["roa"] - df["wacc"]
    df["creates_value"] = df["roa_minus_wacc"] > 0

    # Credit spread
    df["credit_spread"] = df["implied_rd"] - rf

    return df


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    print(f"Loaded {len(df):,} records")

    print("Estimating betas ...")
    beta_df, sector_beta = estimate_betas(df)
    print(f"  Firm betas: {len(beta_df):,}, Sector betas: {len(sector_beta):,}")

    print("Computing WACC ...")
    result = compute_wacc(df, beta_df, sector_beta)

    # Firm-level output
    out_cols = ["cik", "fiscal_year", "sector", "implied_rd", "after_tax_rd",
                "cost_of_equity", "beta_final", "wacc", "roa", "roa_minus_wacc",
                "creates_value", "credit_spread", "market_cap", "equity_value", "debt_value"]
    firm_out = result[out_cols].dropna(subset=["wacc"])
    p1 = DATA_DIR / "F04_firm_wacc.csv"
    firm_out.to_csv(p1, index=False)
    print(f"Saved: {p1} ({len(firm_out):,} rows)")

    # Sector aggregation
    valid = result[result["sector"] != "Unknown"].dropna(subset=["wacc"])
    agg = valid.groupby(["sector", "fiscal_year"]).agg(
        wacc_median=("wacc", "median"),
        re_median=("cost_of_equity", "median"),
        rd_median=("implied_rd", "median"),
        beta_median=("beta_final", "median"),
        spread_median=("credit_spread", "median"),
        pct_value_creators=("creates_value", "mean"),
        roa_median=("roa", "median"),
        n_firms=("cik", "nunique"),
    ).reset_index()

    p2 = DATA_DIR / "F04_wacc.csv"
    agg.to_csv(p2, index=False)
    print(f"Saved: {p2} ({len(agg):,} rows)")

    recent = agg[agg["fiscal_year"] >= 2020]
    if not recent.empty:
        print(f"\n--- WACC (2020+) ---")
        summary = recent.groupby("sector").agg(
            wacc=("wacc_median", "median"),
            re=("re_median", "median"),
            rd=("rd_median", "median"),
            vc=("pct_value_creators", "mean"),
        ).sort_values("wacc", ascending=False)
        for sector, row in summary.iterrows():
            print(f"  {sector:30s}  WACC={row['wacc']:.1%}  Re={row['re']:.1%}  "
                  f"Rd={row['rd']:.1%}  Value+={row['vc']:.0%}")


if __name__ == "__main__":
    run()
