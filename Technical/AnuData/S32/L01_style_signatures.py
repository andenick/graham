#!/usr/bin/env python3
"""
S32 L01: Compute investment-style signatures and flags for every firm-year.

Output: data/firm_year_styles.parquet (cik x fiscal_year x ~50 cols)
  - Continuous scores for each derived metric (ROIC, P/E, NCAV, etc.)
  - Binary flags for each style (compounder, cigar_butt, growth, ...)
  - Multi-label: a firm-year can carry several flags simultaneously.

Builds on Outputs/data/graham_base.parquet (panel) only. No external API calls.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import yaml
import os
DATA_ROOT = Path(os.environ.get("DATA_ROOT", "data"))

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
PANEL_PATH = DATA_ROOT / "graham_base.parquet"
DEFS_PATH = ROOT / "L02_style_definitions.yaml"
OUT_PATH = DATA_DIR / "firm_year_styles.parquet"


def load_panel() -> pd.DataFrame:
    df = pd.read_parquet(PANEL_PATH)
    df = df.sort_values(["cik", "fiscal_year"]).reset_index(drop=True)
    return df


def normalize_sectors(df: pd.DataFrame, mapping: dict) -> pd.DataFrame:
    df["sector"] = df["sector"].replace(mapping)
    return df


def add_derived(df: pd.DataFrame) -> pd.DataFrame:
    """Per-firm-year derived columns required by style flags."""
    g = df.groupby("cik", sort=False)

    # Firm age (years since first appearance in panel)
    df["firm_age"] = g.cumcount()

    # Market cap (USD millions)
    shares = df["shares_outstanding"].where(df["shares_outstanding"].notna(),
                                            df["shares_diluted_weighted"])
    df["market_cap_mn"] = (df["close_price"] * shares) / 1e6

    # Per-share book + earnings
    df["bvps"] = df["stockholders_equity"] / shares
    eps = df["eps_diluted"].where(df["eps_diluted"].notna(), df["eps_basic"])
    df["eps"] = eps

    # P/E and P/B
    with np.errstate(divide="ignore", invalid="ignore"):
        df["pe"] = df["close_price"] / df["eps"].where(df["eps"] > 0)
        df["pb"] = df["close_price"] / df["bvps"].where(df["bvps"] > 0)

    # NCAV per share = (CA - Total Liab) / shares
    df["ncav_per_share"] = (df["current_assets"] - df["total_liabilities"]) / shares
    df["ncav_to_price"] = df["ncav_per_share"] / df["close_price"].where(df["close_price"] > 0)
    df["ncav_to_mcap"] = ((df["current_assets"] - df["total_liabilities"]) / 1e6) / df["market_cap_mn"]

    # EBITDA / EBIT proxies (panel has operating_income; fall back if missing)
    df["ebit"] = df["operating_income"]
    df["ebitda"] = df["ebit"] + df["depreciation_amortization"].fillna(0)

    # Net debt
    df["net_debt"] = df["long_term_debt"].fillna(0) - df["cash_and_equivalents"].fillna(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        df["net_debt_to_ebitda"] = df["net_debt"] / df["ebitda"].where(df["ebitda"] > 0)
        df["debt_to_ebitda"] = df["long_term_debt"] / df["ebitda"].where(df["ebitda"] > 0)

    # ICR
    with np.errstate(divide="ignore", invalid="ignore"):
        df["icr"] = df["ebit"] / df["interest_expense"].where(df["interest_expense"] > 0)

    # Enterprise Value (mkt cap + net debt, mn USD)
    df["ev_mn"] = df["market_cap_mn"] + df["net_debt"] / 1e6

    # Earnings yield (Magic Formula = EBIT/EV)
    with np.errstate(divide="ignore", invalid="ignore"):
        df["ebit_to_ev"] = (df["ebit"] / 1e6) / df["ev_mn"].where(df["ev_mn"] > 0)

    # Capital base for Magic Formula ROC = EBIT / (NWC + NetFA)
    nwc = df["current_assets"] - df["current_liabilities"]
    netfa = df["ppe_net"]
    cap_base = nwc + netfa
    df["roc_magic"] = df["ebit"] / cap_base.where(cap_base > 0)

    # ROIC (post-tax) = NOPAT / invested capital
    tax_rate = df["effective_tax_rate"].clip(0, 0.5).fillna(0.21)
    nopat = df["ebit"] * (1 - tax_rate)
    inv_cap = df["stockholders_equity"].fillna(0) + df["long_term_debt"].fillna(0)
    df["roic"] = nopat / inv_cap.where(inv_cap > 0)

    # Capex / sales
    with np.errstate(divide="ignore", invalid="ignore"):
        df["capex_to_sales"] = df["capital_expenditures"].abs() / df["revenue"].where(df["revenue"] > 0)
        df["ppe_to_sales"] = df["ppe_net"] / df["revenue"].where(df["revenue"] > 0)
        df["sga_to_revenue"] = df["sga_expense"] / df["revenue"].where(df["revenue"] > 0)
        df["fcf_margin"] = df["free_cash_flow"] / df["revenue"].where(df["revenue"] > 0)
        df["rd_intensity"] = df["rd_expense"].fillna(0) / df["revenue"].where(df["revenue"] > 0)
        df["goodwill_to_assets"] = df["goodwill"].fillna(0) / df["total_assets"].where(df["total_assets"] > 0)
        df["payout_ratio"] = (df["dividends_per_share"] * shares) / df["net_income"].where(df["net_income"] > 0)

    # Growth rates (CAGR over rolling windows)
    for col, prefix in [("revenue", "revenue"), ("eps", "eps")]:
        for n in [3, 5]:
            lag = g[col].shift(n)
            with np.errstate(divide="ignore", invalid="ignore"):
                df[f"{prefix}_growth_{n}yr"] = (df[col] / lag).pow(1 / n) - 1

    # Goodwill growth
    for n in [5]:
        lag = g["goodwill"].shift(n)
        with np.errstate(divide="ignore", invalid="ignore"):
            df[f"goodwill_growth_{n}yr"] = (df["goodwill"] / lag.where(lag > 0)).pow(1 / n) - 1

    # 5-yr rolling stats
    for col in ["roic", "gross_margin", "operating_margin", "capex_to_sales", "revenue"]:
        ser = df.groupby("cik", sort=False)[col]
        df[f"{col}_5yr_mean"] = ser.transform(lambda s: s.rolling(5, min_periods=3).mean())
        df[f"{col}_5yr_std"] = ser.transform(lambda s: s.rolling(5, min_periods=3).std())

    # Coefficient of variation (5yr) for cyclicality / defensiveness
    df["operating_margin_cv_5yr"] = (df["operating_margin_5yr_std"].abs() /
                                     df["operating_margin_5yr_mean"].abs())
    df["revenue_cv_5yr"] = df["revenue_5yr_std"] / df["revenue_5yr_mean"].where(df["revenue_5yr_mean"] > 0)

    # ICR rolling 3-year max (zombie definition: ICR<1 for 3 consecutive years)
    icr_ser = df.groupby("cik", sort=False)["icr"]
    df["icr_3yr_max"] = icr_ser.transform(lambda s: s.rolling(3, min_periods=3).max())

    # PEG
    with np.errstate(divide="ignore", invalid="ignore"):
        eps_growth_pct = df["eps_growth_3yr"] * 100
        df["peg"] = df["pe"] / eps_growth_pct.where(eps_growth_pct > 0)

    # Cash runway (years) for hyper-growth firms
    burn = -df["operating_cash_flow"].where(df["operating_cash_flow"] < 0)
    df["cash_runway_years"] = df["cash_and_equivalents"] / burn.where(burn > 0)

    # Annual price return
    df["close_lag1"] = g["close_price"].shift(1)
    df["ret_1y"] = df["close_price"] / df["close_lag1"] - 1

    # Momentum (12-month return = ret_1y here since panel is annual)
    df["mom_12m"] = df["ret_1y"]

    # Volatility of returns over 5 years
    ret_ser = df.groupby("cik", sort=False)["ret_1y"]
    df["ret_vol_5yr"] = ret_ser.transform(lambda s: s.rolling(5, min_periods=3).std())

    # Dividend growth
    div_ser = df.groupby("cik", sort=False)["dividends_per_share"]
    df["div_growth_5yr"] = div_ser.transform(
        lambda s: (s / s.shift(5).where(s.shift(5) > 0)).pow(1 / 5) - 1
    )

    # Altman Z-score (from existing E03 logic; recompute simply here)
    wc = df["current_assets"] - df["current_liabilities"]
    re = df["retained_earnings"]
    ta = df["total_assets"].where(df["total_assets"] > 0)
    tl = df["total_liabilities"]
    mve = df["market_cap_mn"] * 1e6
    sales = df["revenue"]
    df["altman_z"] = (1.2 * (wc / ta) + 1.4 * (re / ta) + 3.3 * (df["ebit"] / ta)
                     + 0.6 * (mve / tl.where(tl > 0)) + 1.0 * (sales / ta))

    return df


def add_quintile_decile_ranks(df: pd.DataFrame) -> pd.DataFrame:
    """Cross-sectional ranks within each fiscal_year."""
    def qcut_safe(s: pd.Series, q: int) -> pd.Series:
        s = s.copy()
        if s.notna().sum() < q * 2:
            return pd.Series(np.nan, index=s.index)
        try:
            return pd.qcut(s.rank(method="first"), q, labels=False) + 1
        except ValueError:
            return pd.Series(np.nan, index=s.index)

    grp = df.groupby("fiscal_year", sort=False)

    # P/E, P/B quintile (1=cheapest)
    df["pe_quintile"] = grp["pe"].transform(lambda s: qcut_safe(s, 5))
    df["pb_quintile"] = grp["pb"].transform(lambda s: qcut_safe(s, 5))

    # Magic Formula combined rank decile (1=best)
    rank_ey = grp["ebit_to_ev"].rank(ascending=False, method="first")
    rank_roc = grp["roc_magic"].rank(ascending=False, method="first")
    combined = rank_ey + rank_roc
    df["magic_combined_rank_decile"] = grp["ebit_to_ev"].transform(
        lambda _: qcut_safe(combined.loc[_.index], 10)
    )

    # Momentum decile (10=top)
    df["mom_12m_decile"] = grp["mom_12m"].transform(lambda s: qcut_safe(s, 10))

    # Vol decile (1=lowest)
    df["ret_vol_5yr_decile"] = grp["ret_vol_5yr"].transform(lambda s: qcut_safe(s, 10))

    # Mkt cap quintile (1=smallest)
    df["mcap_quintile"] = grp["market_cap_mn"].transform(lambda s: qcut_safe(s, 5))

    # Quality composite decile (Asness QMJ proxy: profitability + growth + safety + payout)
    z = lambda s: (s - s.mean()) / s.std() if s.std() > 0 else pd.Series(0, index=s.index)
    df["q_prof"] = grp["roic"].transform(z)
    df["q_growth"] = grp["eps_growth_5yr"].transform(z)
    df["q_safety"] = grp["debt_to_equity"].transform(lambda s: -z(s))
    df["q_payout"] = grp["payout_ratio"].transform(z)
    df["quality_composite"] = (df["q_prof"].fillna(0) + df["q_growth"].fillna(0)
                              + df["q_safety"].fillna(0) + df["q_payout"].fillna(0))
    df["quality_composite_decile"] = grp["quality_composite"].transform(lambda s: qcut_safe(s, 10))

    return df


def compute_industry_capex_cycle(df: pd.DataFrame) -> pd.DataFrame:
    """Industry-level capex/D&A 2-year average, joined back."""
    ind = df.groupby(["sector", "fiscal_year"], sort=False).agg(
        ind_capex=("capital_expenditures", lambda s: s.abs().sum()),
        ind_dna=("depreciation_amortization", "sum"),
    ).reset_index()
    ind["ind_capex_to_dna"] = ind["ind_capex"] / ind["ind_dna"].where(ind["ind_dna"] > 0)
    ind["ind_capex_to_dna_2yr"] = (ind.sort_values(["sector", "fiscal_year"])
                                    .groupby("sector")["ind_capex_to_dna"]
                                    .transform(lambda s: s.rolling(2, min_periods=2).mean()))
    df = df.merge(ind[["sector", "fiscal_year", "ind_capex_to_dna_2yr"]],
                  on=["sector", "fiscal_year"], how="left")
    df = df.rename(columns={"ind_capex_to_dna_2yr": "industry_capex_to_dna_2yr"})
    return df


def assign_flags(df: pd.DataFrame, defs: dict) -> pd.DataFrame:
    """Multi-label binary flags per style."""
    sec_excluded = lambda s, names: s["sector"].isin(names) if names else pd.Series(False, index=s.index)

    def safe_lt(col, val):
        return df[col].lt(val) & df[col].notna()

    def safe_le(col, val):
        return df[col].le(val) & df[col].notna()

    def safe_ge(col, val):
        return df[col].ge(val) & df[col].notna()

    def safe_gt(col, val):
        return df[col].gt(val) & df[col].notna()

    F = pd.DataFrame(index=df.index)

    F["cigar_butt"] = (safe_ge("ncav_to_price", 1.5) & safe_le("market_cap_mn", 300)
                       & ~df["sector"].isin(["Financials", "Financial Services", "Real Estate", "Utilities"]))

    F["net_net"] = (safe_ge("ncav_to_mcap", 1.0)
                    & ~df["sector"].isin(["Financials", "Financial Services", "Real Estate", "Utilities"]))

    F["classic_value"] = ((df["pe_quintile"] == 1) & (df["pb_quintile"] == 1)
                          & safe_gt("net_income", 0))

    F["magic_formula"] = ((df["magic_combined_rank_decile"] == 1)
                          & ~df["sector"].isin(["Financials", "Financial Services", "Utilities"]))

    F["compounder"] = (safe_ge("roic_5yr_mean", 0.15) & safe_le("roic_5yr_std", 0.05)
                       & safe_le("capex_to_sales_5yr_mean", 0.05)
                       & safe_le("net_debt_to_ebitda", 2.0)
                       & safe_le("gross_margin_5yr_std", 0.05)
                       & ~df["sector"].isin(["Financials", "Financial Services", "Real Estate"]))

    F["garp"] = (safe_lt("peg", 1.0) & safe_ge("eps_growth_3yr", 0.15)
                 & safe_le("eps_growth_3yr", 0.30)
                 & safe_ge("roe", 0.15) & safe_le("debt_to_equity", 1.0))

    F["growth"] = (safe_ge("revenue_growth_3yr", 0.20) & safe_ge("eps_growth_3yr", 0.20)
                   & safe_gt("net_income", 0))

    F["hyper_growth"] = (safe_ge("revenue_growth_3yr", 0.40)
                         & safe_le("operating_margin", 0.05)
                         & safe_ge("cash_runway_years", 2.0))

    F["cyclical"] = (safe_ge("operating_margin_cv_5yr", 0.5) & safe_ge("ppe_to_sales", 0.4)
                     & df["sector"].isin(["Energy", "Materials", "Industrials", "Consumer Discretionary"]))

    F["defensive"] = (safe_le("revenue_cv_5yr", 0.08) & safe_le("operating_margin_cv_5yr", 0.20)
                      & df["sector"].isin(["Consumer Staples", "Utilities", "Healthcare"]))

    F["dividend_aristocrat"] = (safe_ge("div_streak", 15) & safe_gt("div_growth_5yr", 0)
                                & safe_le("payout_ratio", 0.80))

    F["distressed"] = (safe_lt("altman_z", 1.8) & safe_lt("net_income", 0)
                       & safe_ge("debt_to_ebitda", 6))

    F["quality_factor"] = df["quality_composite_decile"] == 10

    F["momentum"] = df["mom_12m_decile"] == 10

    F["low_vol"] = df["ret_vol_5yr_decile"] == 1

    F["size_small"] = df["mcap_quintile"] == 1

    F["hidden_champion"] = (safe_ge("market_cap_mn", 200) & safe_le("market_cap_mn", 5000)
                            & safe_ge("gross_margin", 0.35) & safe_ge("roic_5yr_mean", 0.15)
                            & safe_ge("revenue_growth_5yr", 0.08) & safe_le("revenue_growth_5yr", 0.15)
                            & safe_le("sga_to_revenue", 0.20))

    F["serial_acquirer"] = (safe_ge("goodwill_growth_5yr", 0.20)
                            & safe_ge("goodwill_to_assets", 0.30)
                            & safe_ge("eps_growth_3yr", 0.10))

    F["asset_light"] = (safe_lt("ppe_to_sales", 0.15) & safe_ge("roic_5yr_mean", 0.20)
                        & safe_ge("fcf_margin", 0.15))

    F["asset_heavy"] = safe_ge("ppe_to_sales", 0.5) & safe_ge("capex_to_sales", 0.10)

    F["zombie"] = safe_le("icr_3yr_max", 1.0) & safe_ge("firm_age", 10)

    F["spawner"] = (safe_ge("roic_5yr_mean", 0.20) & safe_ge("revenue_growth_5yr", 0.10)
                    & safe_ge("rd_intensity", 0.05) & safe_ge("market_cap_mn", 1000))

    F["capital_cycle_play"] = (safe_lt("industry_capex_to_dna_2yr", 0.8)
                               & safe_ge("icr", 2.0))

    # Prefix flags with style_
    F = F.add_prefix("style_").astype("Int8")
    return pd.concat([df, F], axis=1)


def main() -> None:
    print("[L01] Loading panel...")
    df = load_panel()
    defs = yaml.safe_load(DEFS_PATH.read_text())
    df = normalize_sectors(df, defs["sector_normalization"])

    print(f"[L01] Panel: {len(df):,} rows x {len(df.columns)} cols")

    print("[L01] Computing derived metrics...")
    df = add_derived(df)

    print("[L01] Computing cross-sectional ranks...")
    df = add_quintile_decile_ranks(df)

    print("[L01] Computing industry capex cycle...")
    df = compute_industry_capex_cycle(df)

    print("[L01] Assigning style flags...")
    df = assign_flags(df, defs)

    # Project to compact output: identifiers + derived + flags
    keep_cols = [
        "cik", "ticker", "company_name", "sector", "industry", "fiscal_year",
        "firm_age", "market_cap_mn", "revenue", "net_income", "ebit", "ebitda",
        "pe", "pb", "ncav_to_price", "ncav_to_mcap",
        "ebit_to_ev", "roc_magic", "roic", "roic_5yr_mean", "roic_5yr_std",
        "capex_to_sales", "capex_to_sales_5yr_mean",
        "ppe_to_sales", "fcf_margin", "rd_intensity", "goodwill_to_assets",
        "goodwill_growth_5yr", "sga_to_revenue", "payout_ratio",
        "revenue_growth_3yr", "revenue_growth_5yr",
        "eps_growth_3yr", "eps_growth_5yr", "peg",
        "operating_margin", "operating_margin_cv_5yr", "revenue_cv_5yr",
        "gross_margin", "gross_margin_5yr_std",
        "icr", "icr_3yr_max", "net_debt_to_ebitda", "debt_to_ebitda", "debt_to_equity",
        "altman_z", "cash_runway_years", "ret_1y", "mom_12m", "ret_vol_5yr",
        "div_streak", "div_growth_5yr",
        "pe_quintile", "pb_quintile", "magic_combined_rank_decile",
        "mom_12m_decile", "ret_vol_5yr_decile", "mcap_quintile",
        "quality_composite", "quality_composite_decile",
        "industry_capex_to_dna_2yr",
        "close_price",
    ]
    flag_cols = [c for c in df.columns if c.startswith("style_")]
    out = df[keep_cols + flag_cols].copy()

    out.to_parquet(OUT_PATH, index=False)

    # Summary
    print(f"\n[L01] Wrote {OUT_PATH} ({len(out):,} rows, {len(out.columns)} cols)")
    print("\n[L01] Style flag totals (firm-years tagged):")
    summary = out[flag_cols].sum().sort_values(ascending=False)
    for name, n in summary.items():
        print(f"  {name:35s}  {int(n):8,}  ({n/len(out)*100:.2f}%)")


if __name__ == "__main__":
    main()
