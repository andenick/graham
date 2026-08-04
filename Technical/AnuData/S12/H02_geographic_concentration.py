#!/usr/bin/env python3
"""
H02: Geographic Concentration — state-level analysis.

Uses SEC EDGAR submissions API to get state of incorporation for each CIK.
Falls back to FFIEC state data for banks.
"""

import json
import os
import time
import warnings
from pathlib import Path

import pandas as pd
import requests

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base.parquet"
FFIEC_FILE = Path(__file__).parent.parent / "S17" / "data" / "ffiec_bank_panel.parquet"
MIN_YEAR = 2008

# SEC EDGAR fair-access policy requires a descriptive User-Agent carrying a real
# contact address of *whoever is making the request*. Set SEC_USER_AGENT to your
# own value (see .env.example), e.g. "Graham Research you@example.com".
SEC_USER_AGENT = os.environ.get("SEC_USER_AGENT", "").strip()
if not SEC_USER_AGENT:
    SEC_USER_AGENT = "Graham Research (SEC_USER_AGENT unset)"
    warnings.warn(
        "SEC_USER_AGENT is not set. SEC EDGAR fair-access policy "
        "(https://www.sec.gov/os/accessing-edgar-data) requires a descriptive "
        "User-Agent containing your own contact address; requests may be "
        "throttled or refused. Set SEC_USER_AGENT (see .env.example).",
        RuntimeWarning,
        stacklevel=2,
    )

SEC_HEADERS = {"User-Agent": SEC_USER_AGENT}
BATCH_SIZE = 200
DELAY = 0.12


def fetch_state_from_sec(ciks: list[str]) -> pd.DataFrame:
    """Fetch state of incorporation from SEC EDGAR submissions API."""
    results = []
    for i, cik in enumerate(ciks):
        cik_padded = cik.zfill(10)
        url = f"https://data.sec.gov/submissions/CIK{cik_padded}.json"
        try:
            r = requests.get(url, headers=SEC_HEADERS, timeout=10)
            if r.status_code == 200:
                data = r.json()
                results.append({
                    "cik": cik,
                    "state_inc": data.get("stateOfIncorporation", ""),
                    "state_bus": data.get("addresses", {}).get("business", {}).get("stateOrCountry", ""),
                    "city": data.get("addresses", {}).get("business", {}).get("city", ""),
                })
        except Exception:
            pass

        if (i + 1) % 100 == 0:
            print(f"  Fetched {i + 1}/{len(ciks)} ({len(results)} matched)")
        time.sleep(DELAY)

    return pd.DataFrame(results) if results else pd.DataFrame()


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    df = df[df["fiscal_year"] >= MIN_YEAR]
    all_ciks = sorted(df["cik"].unique().tolist())
    print(f"Panel: {len(df):,} records, {len(all_ciks):,} CIKs")

    # Start with FFIEC bank states
    state_map = pd.DataFrame()
    if FFIEC_FILE.exists():
        ffiec = pd.read_parquet(FFIEC_FILE)
        if "state" in ffiec.columns and "cik" in ffiec.columns:
            bank_states = ffiec.dropna(subset=["cik", "state"])[["cik", "state"]].drop_duplicates("cik")
            bank_states.columns = ["cik", "state_bus"]
            state_map = bank_states
            print(f"  FFIEC bank states: {len(bank_states)} banks")

    # Fetch from SEC API (sample — first 2000 CIKs to keep under 5 min)
    sample_size = min(2000, len(all_ciks))
    sample_ciks = all_ciks[:sample_size]
    print(f"Fetching state info for {sample_size} CIKs from SEC EDGAR ...")

    sec_states = fetch_state_from_sec(sample_ciks)
    if not sec_states.empty:
        print(f"  SEC states: {len(sec_states)} matched")
        if not state_map.empty:
            state_map = pd.concat([state_map, sec_states[["cik", "state_bus"]]], ignore_index=True)
            state_map = state_map.drop_duplicates("cik", keep="first")
        else:
            state_map = sec_states[["cik", "state_bus"]].rename(columns={"state_bus": "state_bus"})

    if state_map.empty:
        print("No state data collected")
        return

    # Merge into panel and aggregate
    df = df.merge(state_map.rename(columns={"state_bus": "state"}), on="cik", how="left")
    has_state = df["state"].notna().sum()
    print(f"  State coverage: {has_state:,}/{len(df):,} ({has_state/len(df):.0%})")

    # State-level aggregation
    state_yr = df.dropna(subset=["state"]).groupby(["state", "fiscal_year"]).agg(
        n_firms=("cik", "nunique"),
        total_assets_bn=("total_assets", lambda x: x.sum() / 1e9),
        median_roa=("roa", "median"),
        revenue_bn=("revenue", lambda x: x.sum() / 1e9),
    ).reset_index()

    path = DATA_DIR / "H02_state_panel.csv"
    state_yr.to_csv(path, index=False)
    print(f"Saved: {path} ({len(state_yr):,} rows)")

    # Top states
    recent = state_yr[state_yr["fiscal_year"] >= 2020]
    if not recent.empty:
        top = recent.groupby("state").agg(
            firms=("n_firms", "median"),
            assets=("total_assets_bn", "median"),
            roa=("median_roa", "median"),
        ).sort_values("assets", ascending=False).head(15)

        print(f"\n--- Top States by Assets (2020+) ---")
        for state, row in top.iterrows():
            print(f"  {state:5s}  Firms={int(row['firms']):>5,}  Assets=${row['assets']:>8,.0f}B  ROA={row['roa']:+.3f}")


if __name__ == "__main__":
    run()
