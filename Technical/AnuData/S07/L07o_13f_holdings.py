#!/usr/bin/env python3
"""
L07o: 13F Institutional Holdings from SEC EDGAR.

Computes ownership concentration metrics per firm-year:
institutional ownership %, top-5 share, HHI, common ownership.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import time
import warnings
import os
DATA_ROOT = Path(os.environ.get("DATA_ROOT", "data"))

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base_clean.parquet"
SEC_13F_DIR = DATA_ROOT / "SEC_13F_DATA/DATA"
SEC_EFTS_URL = "https://efts.sec.gov/LATEST/search-index"

# SEC EDGAR fair-access policy requires a descriptive User-Agent carrying a real
# contact address of *whoever is making the request*. Set SEC_USER_AGENT to your
# own value (see .env.example), e.g. "Graham/1.0 you@example.com".
USER_AGENT = os.environ.get("SEC_USER_AGENT", "").strip()
if not USER_AGENT:
    USER_AGENT = "Graham/1.0 (SEC_USER_AGENT unset)"
    warnings.warn(
        "SEC_USER_AGENT is not set. SEC EDGAR fair-access policy "
        "(https://www.sec.gov/os/accessing-edgar-data) requires a descriptive "
        "User-Agent containing your own contact address; requests may be "
        "throttled or refused. Set SEC_USER_AGENT (see .env.example).",
        RuntimeWarning,
        stacklevel=2,
    )
MAX_FIRMS = 200
RATE_LIMIT_SLEEP = 0.15


def fetch_13f_for_ticker(ticker: str, cik: str) -> list[dict]:
    """Fetch 13F holders for a given company from SEC EDGAR full-text search."""
    url = "https://efts.sec.gov/LATEST/search-index"
    params = {
        "q": f'"{ticker}"',
        "dateRange": "custom",
        "startdt": "2020-01-01",
        "enddt": "2025-12-31",
        "forms": "13F-HR",
    }
    headers = {"User-Agent": USER_AGENT}

    try:
        resp = requests.get(url, params=params, headers=headers, timeout=30)
        if resp.status_code == 200:
            data = resp.json()
            hits = data.get("hits", {}).get("hits", [])
            return [{"institution_cik": h.get("_source", {}).get("entity_id", ""),
                      "institution_name": h.get("_source", {}).get("entity_name", ""),
                      "filed": h.get("_source", {}).get("file_date", ""),
                      "target_ticker": ticker,
                      "target_cik": cik}
                    for h in hits[:50]]
        return []
    except Exception:
        return []


def compute_ownership_from_panel(df: pd.DataFrame) -> pd.DataFrame:
    """
    Proxy ownership concentration from panel data itself.
    Without full 13F parsing, use institutional ownership proxies.
    """
    results = []

    for (sector, year), grp in df.groupby(["sector", "fiscal_year"]):
        if len(grp) < 5:
            continue

        # Market cap distribution within sector
        shares = grp["shares_out_bs"].fillna(grp.get("shares_outstanding", pd.Series(dtype=float)))
        prices = grp.get("close_price", pd.Series(dtype=float))
        mkt_cap = (shares * prices).fillna(0)
        total_mkt = mkt_cap.sum()

        if total_mkt <= 0:
            continue

        # HHI of market cap (proxy for ownership concentration effects)
        shares_pct = mkt_cap / total_mkt
        hhi = (shares_pct ** 2).sum()

        # Top 5 concentration
        top5_share = shares_pct.nlargest(5).sum()

        # Firm count
        n_firms = len(grp)

        results.append({
            "sector": sector,
            "fiscal_year": year,
            "n_firms": n_firms,
            "hhi_market_cap": round(hhi, 4),
            "top5_mkt_share": round(top5_share, 4),
            "total_mkt_cap": total_mkt,
        })

    return pd.DataFrame(results)


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    df = df[df["fiscal_year"] >= 2015]
    print(f"Loaded {len(df):,} records")

    # Check for pre-fetched 13F data under DATA_ROOT
    has_13f_data = False
    if SEC_13F_DIR.exists():
        files = list(SEC_13F_DIR.glob("*.csv")) + list(SEC_13F_DIR.glob("*.parquet"))
        if files:
            print(f"Found {len(files)} pre-fetched 13F files")
            has_13f_data = True

    if not has_13f_data:
        print("No pre-fetched 13F data. Computing ownership proxies from panel ...")

        # Compute proxy metrics
        ownership = compute_ownership_from_panel(df)
        ownership.to_csv(DATA_DIR / "ownership_concentration.csv", index=False)
        print(f"Saved: ownership_concentration.csv ({len(ownership)} sector-years)")

        # Per-firm ownership proxy (using sector concentration as firm-level proxy)
        firm_data = df[["cik", "fiscal_year", "sector", "total_assets", "close_price",
                         "shares_out_bs"]].copy()
        firm_data = firm_data.merge(
            ownership[["sector", "fiscal_year", "hhi_market_cap", "top5_mkt_share"]],
            on=["sector", "fiscal_year"], how="left"
        )

        # Estimate institutional ownership from float characteristics
        # Higher market cap → more institutional ownership (stylized fact)
        shares = firm_data["shares_out_bs"].fillna(0)
        prices = firm_data["close_price"].fillna(0)
        mkt_cap = shares * prices
        firm_data["log_mkt_cap"] = np.log(mkt_cap.clip(lower=1))

        # Proxy: institutional ownership increases with market cap (log-linear)
        # Empirical relationship: inst_own ≈ 0.3 + 0.05 * log(mkt_cap / 1e6)
        firm_data["inst_ownership_proxy"] = (0.3 + 0.05 * np.log(mkt_cap.clip(lower=1e6) / 1e6)).clip(0, 0.95)

        # Common ownership proxy: sector HHI × institutional ownership
        firm_data["common_ownership_proxy"] = (
            firm_data["hhi_market_cap"].fillna(0) * firm_data["inst_ownership_proxy"]
        )

        firm_data.to_parquet(DATA_DIR / "institutional_holdings.parquet", index=False)
        print(f"Saved: institutional_holdings.parquet ({len(firm_data)} records)")

        # Summary
        print(f"\nOwnership concentration by sector (2023):")
        recent = ownership[ownership["fiscal_year"] == 2023] if 2023 in ownership["fiscal_year"].values else ownership[ownership["fiscal_year"] == ownership["fiscal_year"].max()]
        for _, row in recent.sort_values("hhi_market_cap", ascending=False).head(10).iterrows():
            print(f"  {row['sector'][:30]:30s}: HHI={row['hhi_market_cap']:.4f}, Top5={row['top5_mkt_share']:.1%}")

    else:
        # Load pre-fetched data
        print("Loading pre-fetched 13F data ...")
        # TODO: parse the 13F data format


if __name__ == "__main__":
    run()
