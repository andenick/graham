#!/usr/bin/env python3
"""
S35 G04: Style portfolio backtest.

For each style flag, build an annually-rebalanced equal-weighted portfolio:
at the end of fiscal year t, hold all firms tagged with that style; held for
1 year; rebalance.

Compute portfolio cumulative return vs equal-weighted market benchmark over
the panel period. Survivor-biased (no delisting returns), use as relative
ranking, not absolute performance.

Output:
  data/G04_portfolio_returns.csv (year x style x portfolio_return)
  data/G04_portfolio_summary.csv (style x CAGR, Sharpe, max drawdown)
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

merged = styles.merge(panel[["cik", "fiscal_year", "fwd_ret"]],
                     on=["cik", "fiscal_year"], how="left")

flag_cols = [c for c in styles.columns if c.startswith("style_")]
years = sorted(merged.fiscal_year.unique())

# Market benchmark = equal-weight all firms with valid fwd return
market_records = []
for y in years:
    sub = merged[(merged.fiscal_year == y) & merged.fwd_ret.notna()]
    if len(sub) >= 30:
        market_records.append({"year": y, "ret": sub["fwd_ret"].mean()})
market = pd.DataFrame(market_records)

# Portfolios
records = []
for col in flag_cols:
    for y in years:
        sub = merged[(merged.fiscal_year == y)
                    & merged[col].fillna(0).astype(bool)
                    & merged.fwd_ret.notna()]
        if len(sub) < 10:
            continue
        records.append({
            "style": col.replace("style_", ""),
            "year": int(y),
            "n_holdings": len(sub),
            "portfolio_return": sub["fwd_ret"].mean(),
        })

port = pd.DataFrame(records)
port = port.merge(market.rename(columns={"ret": "market_return"}), on="year", how="left")
port["excess"] = port["portfolio_return"] - port["market_return"]
port.to_csv(DATA_DIR / "G04_portfolio_returns.csv", index=False)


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
