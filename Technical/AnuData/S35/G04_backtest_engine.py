#!/usr/bin/env python3
"""
S35 G04: Style portfolio backtest.

For each style flag, build an annually-rebalanced equal-weighted portfolio:
at the end of fiscal year t, hold all firms tagged with that style; held for
1 year; rebalance.

Compute portfolio cumulative return vs equal-weighted market benchmark over
the panel period.

Delisting correction (added 2026-12-19). A firm held at the end of fiscal year
t with no price at t+1 used to drop out of the portfolio, which biases returns
up (survivorship). When `data/exits_edgar.parquet` (built by L02_exit_index.py
from SEC EDGAR filings) shows the firm leaving in calendar year t or t+1, the
holding gets a proxy return instead:
  merger                               ->   0%  (exit at the last price)
  exchange_delisting / deregistration  -> -30%  (Shumway 1997, performance
                                                 delistings on NYSE/AMEX)
These are estimates, not CRSP delisting returns, and every such return is
flagged proxy=True. Firms with no exit filing still drop out. The summary is
written with and without the correction so the two rankings can be compared.

Output:
  data/G04_portfolio_returns.csv (year x style x portfolio_return; corrected)
  data/G04_portfolio_summary.csv (style x CAGR, Sharpe, max drawdown; corrected)
  data/G04_portfolio_summary_uncorrected.csv (same, without the correction)
  data/G04_delisting_proxy_returns.csv (each proxy return applied)
  figures/G04_cumulative_returns.png
"""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os
DATA_ROOT = Path(os.environ.get("DATA_ROOT", "data"))

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

STYLES = Path(__file__).resolve().parents[1] / "S32/data/firm_year_styles.parquet"
PANEL = DATA_ROOT / "graham_base.parquet"

styles = pd.read_parquet(STYLES)
styles["cik"] = styles["cik"].astype(str)
panel = pd.read_parquet(PANEL)[["cik", "fiscal_year", "close_price"]].dropna()
panel["cik"] = panel["cik"].astype(str)
panel = panel.sort_values(["cik", "fiscal_year"])
panel["close_next"] = panel.groupby("cik")["close_price"].shift(-1)
panel["fwd_ret"] = (panel["close_next"] / panel["close_price"] - 1).clip(-0.95, 3.0)
panel["fwd_ret_uncorrected"] = panel["fwd_ret"]
panel["proxy"] = False

# Delisting correction (see docstring)
EXITS = DATA_DIR / "exits_edgar.parquet"
PROXY_RETURN = {"merger": 0.0, "exchange_delisting": -0.30, "deregistration": -0.30}
if EXITS.exists():
    exits = pd.read_parquet(EXITS)[["cik", "exit_date", "exit_reason"]]
    exits["cik"] = exits["cik"].astype(str)
    exits["exit_year"] = pd.to_datetime(exits["exit_date"]).dt.year
    last_row = panel.groupby("cik")["fiscal_year"].transform("max") == panel["fiscal_year"]
    gap = panel["close_next"].isna() & last_row
    cand = panel[gap].reset_index().merge(exits, on="cik", how="inner")
    cand = cand[cand["exit_year"].between(cand["fiscal_year"], cand["fiscal_year"] + 1)
                & cand["exit_reason"].isin(list(PROXY_RETURN))]
    panel.loc[cand["index"], "fwd_ret"] = cand["exit_reason"].map(PROXY_RETURN).values
    panel.loc[cand["index"], "proxy"] = True
    cand[["cik", "fiscal_year", "exit_date", "exit_reason"]].assign(
        proxy_return=cand["exit_reason"].map(PROXY_RETURN).values, proxy=True
    ).to_csv(DATA_DIR / "G04_delisting_proxy_returns.csv", index=False)
    print(f"[G04] Delisting proxy returns applied: {len(cand):,} firm-years")
else:
    print("[G04] exits_edgar.parquet not found: no delisting correction (survivor-biased)")

merged = styles.merge(panel[["cik", "fiscal_year", "fwd_ret", "fwd_ret_uncorrected"]],
                     on=["cik", "fiscal_year"], how="left")

flag_cols = [c for c in styles.columns if c.startswith("style_")]
years = sorted(merged.fiscal_year.unique())


def metrics(returns: pd.Series) -> dict:
    n = len(returns)
    if n < 5:
        return {"cagr": np.nan, "sharpe": np.nan, "max_dd": np.nan, "n": n}
    cum = (1 + returns).cumprod()
    cagr = cum.iloc[-1] ** (1 / n) - 1
    sharpe = returns.mean() / returns.std() * np.sqrt(1)  # annual already
    peaks = cum.cummax()
    max_dd = ((cum - peaks) / peaks).min()
    return {"cagr": cagr, "sharpe": sharpe, "max_dd": max_dd, "n": n}


def backtest(ret_col: str):
    """Equal-weight style portfolios and market benchmark on one return column."""
    # Market benchmark = equal-weight all firms with valid fwd return
    market_records = []
    for y in years:
        sub = merged[(merged.fiscal_year == y) & merged[ret_col].notna()]
        if len(sub) >= 30:
            market_records.append({"year": y, "ret": sub[ret_col].mean()})
    market = pd.DataFrame(market_records)

    # Portfolios
    records = []
    for col in flag_cols:
        for y in years:
            sub = merged[(merged.fiscal_year == y)
                        & merged[col].fillna(0).astype(bool)
                        & merged[ret_col].notna()]
            if len(sub) < 10:
                continue
            records.append({
                "style": col.replace("style_", ""),
                "year": int(y),
                "n_holdings": len(sub),
                "portfolio_return": sub[ret_col].mean(),
            })
    port = pd.DataFrame(records)
    port = port.merge(market.rename(columns={"ret": "market_return"}), on="year", how="left")
    port["excess"] = port["portfolio_return"] - port["market_return"]

    # Portfolio summary
    records = []
    for style, sub in port.groupby("style"):
        sub = sub.sort_values("year")
        m = metrics(sub["portfolio_return"])
        me = metrics(sub["excess"])
        records.append({
            "style": style,
            "n_years": m["n"],
            "cagr": m["cagr"],
            "cagr_excess": me["cagr"],
            "sharpe": m["sharpe"],
            "max_dd": m["max_dd"],
            "mean_holdings": sub["n_holdings"].mean(),
        })
    summary = pd.DataFrame(records).sort_values("cagr", ascending=False)
    return port, summary, market


port_raw, summary_raw, _ = backtest("fwd_ret_uncorrected")
summary_raw.to_csv(DATA_DIR / "G04_portfolio_summary_uncorrected.csv", index=False)

port, summary, market = backtest("fwd_ret")
port.to_csv(DATA_DIR / "G04_portfolio_returns.csv", index=False)
summary.to_csv(DATA_DIR / "G04_portfolio_summary.csv", index=False)

# Plot cumulative returns for top 8 styles + market
top_styles = summary.nlargest(8, "cagr")["style"].tolist()
fig, ax = plt.subplots(figsize=(13, 7))
mkt_cum = (1 + market.set_index("year")["ret"]).cumprod()
ax.plot(mkt_cum.index, mkt_cum.values, label="Market (EW)", color="black", linewidth=2)
for style in top_styles:
    sub = port[port["style"] == style].sort_values("year")
    cum = (1 + sub["portfolio_return"]).cumprod()
    ax.plot(sub["year"], cum.values, label=style, alpha=0.85, linewidth=1.4)
ax.set_yscale("log")
ax.set_xlabel("Year"); ax.set_ylabel("Cumulative growth ($1 invested, log scale)")
ax.set_title("Style portfolio cumulative returns (annual rebalance, equal-weight)")
ax.legend(loc="upper left", fontsize=9)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(FIG_DIR / "G04_cumulative_returns.png", dpi=120, bbox_inches="tight")
plt.close()

print(f"[G04] Wrote {len(port)} portfolio-year rows + {len(summary)} style summaries")
print("\n[G04] Top styles by CAGR:")
for _, r in summary.head(10).iterrows():
    print(f"  {r['style']:25s}  CAGR={r['cagr']*100:6.2f}%  excess={r['cagr_excess']*100:+6.2f}%  "
          f"Sharpe={r['sharpe']:5.2f}  MaxDD={r['max_dd']*100:7.2f}%  N={r['n_years']:,}yr")
