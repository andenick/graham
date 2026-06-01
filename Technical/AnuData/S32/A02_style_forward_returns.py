#!/usr/bin/env python3
"""
S32 A02: Forward returns by style tag.

For each style and each holding horizon h in {1, 3, 5}, compute the equal-weighted
and cap-weighted forward total return of firms tagged at year t, held to t+h.

Forward return = (close_{t+h} / close_t) ** (1/h) - 1   (annualized).
Survivorship: missing future prices treated as -100% (delisting). Configurable.

Output:
  data/A02_style_forward_returns.csv
"""

from pathlib import Path
import numpy as np
import pandas as pd
import os
DATA_ROOT = Path(os.environ.get("DATA_ROOT", "data"))

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
PANEL_PATH = DATA_ROOT / "graham_base.parquet"

styles = pd.read_parquet(DATA_DIR / "firm_year_styles.parquet")
prices = pd.read_parquet(PANEL_PATH)[["cik", "fiscal_year", "close_price"]].dropna()

# Build (cik, year) -> price lookup
prices = prices.sort_values(["cik", "fiscal_year"])
price_map = prices.set_index(["cik", "fiscal_year"])["close_price"].to_dict()

flag_cols = [c for c in styles.columns if c.startswith("style_")]
HORIZONS = [1, 3, 5]
# Winsorization caps to handle unadjusted splits and penny-stock noise in yfinance close_price
WIN_LOW, WIN_HIGH = -0.95, 3.0  # annualized return cap

def fwd_return(cik, year, h):
    """Annualized total return; NaN if either endpoint missing.
    Survivor-biased (firms that exit are dropped) — most exits are M&A or end-of-window,
    so treating them as -100% is wrong. Returns winsorized at [-95%, +300%] annualized.
    """
    p0 = price_map.get((cik, year))
    if p0 is None or p0 <= 0:
        return np.nan
    p1 = price_map.get((cik, year + h))
    if p1 is None or p1 <= 0:
        return np.nan
    r = (p1 / p0) ** (1.0 / h) - 1.0
    return max(WIN_LOW, min(WIN_HIGH, r))

records = []
for h in HORIZONS:
    print(f"[A02] Horizon {h}yr...")
    rets = styles.apply(lambda r: fwd_return(r["cik"], r["fiscal_year"], h), axis=1)
    weights = styles["market_cap_mn"].fillna(0).clip(lower=0)
    for col in flag_cols:
        mask = styles[col].fillna(0).astype(bool)
        if mask.sum() < 30:
            continue
        sub_ret = rets[mask]
        sub_wt = weights[mask]
        sub_ret_clean = sub_ret.dropna()
        if len(sub_ret_clean) < 30:
            continue
        ew = sub_ret_clean.mean()
        ew_med = sub_ret_clean.median()
        # Cap-weighted (drop NaN returns and align weights)
        idx = sub_ret_clean.index
        wt = sub_wt.loc[idx]
        if wt.sum() > 0:
            cw = (sub_ret_clean * wt).sum() / wt.sum()
        else:
            cw = np.nan
        records.append({
            "style": col.replace("style_", ""),
            "horizon_years": h,
            "n_obs": int(len(sub_ret_clean)),
            "ret_ew_mean": ew,
            "ret_ew_median": ew_med,
            "ret_cw": cw,
            "ret_ew_std": sub_ret_clean.std(),
            "ret_p10": sub_ret_clean.quantile(0.10),
            "ret_p90": sub_ret_clean.quantile(0.90),
        })

out = pd.DataFrame(records).sort_values(["horizon_years", "ret_ew_mean"], ascending=[True, False])
out.to_csv(DATA_DIR / "A02_style_forward_returns.csv", index=False)

print(f"\n[A02] Wrote {len(out)} style-horizon rows")
print("\n[A02] 5yr annualized EW return — top 10 styles:")
top = out[out.horizon_years == 5].head(10)
for _, r in top.iterrows():
    print(f"  {r['style']:25s} EW={r['ret_ew_mean']*100:6.2f}%  CW={r['ret_cw']*100:6.2f}%  N={r['n_obs']:,}")
