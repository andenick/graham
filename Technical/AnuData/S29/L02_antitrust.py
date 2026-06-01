#!/usr/bin/env python3
"""
L02: Antitrust enforcement impact — merger waves and concentration events.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base_clean.parquet"
IND_PANEL = Path(__file__).parent.parent / "S22" / "data" / "K01_industry_panel.csv"
MIN_YEAR = 2008

ANTITRUST_EVENTS = [
    {"sic_2digit": 73, "year": 2020, "event": "Big Tech antitrust (DOJ v Google)"},
    {"sic_2digit": 28, "year": 2016, "event": "Pharma merger wave (Pfizer-Allergan blocked)"},
    {"sic_2digit": 60, "year": 2008, "event": "Bank merger wave (GFC consolidation)"},
    {"sic_2digit": 48, "year": 2018, "event": "Telecom (T-Mobile/Sprint)"},
    {"sic_2digit": 45, "year": 2013, "event": "Airlines (AA-US Airways)"},
]


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if not IND_PANEL.exists():
        print("ERROR: K01 industry panel not found")
        return

    ind = pd.read_csv(IND_PANEL)
    ind["sic_2digit"] = ind["sic_code"] // 100
    print(f"Industry panel: {len(ind):,} industry-years")

    # Detect merger waves: years when HHI jumps >5pp
    ind = ind.sort_values(["sic_code", "fiscal_year"])
    ind["hhi_change"] = ind.groupby("sic_code")["hhi_revenue"].diff()
    merger_waves = ind[ind["hhi_change"] > 0.05][["sic_code", "fiscal_year", "hhi_change", "industry"]].copy()
    merger_waves = merger_waves.sort_values("hhi_change", ascending=False)
    print(f"\nMerger waves (HHI jump >5pp): {len(merger_waves)}")
    for _, row in merger_waves.head(10).iterrows():
        print(f"  SIC {int(row['sic_code'])} ({row['industry'][:30]}), {int(row['fiscal_year'])}: ΔHHI={row['hhi_change']:.4f}")

    # Event studies for known antitrust events
    print("\n=== Antitrust Event Studies ===")
    event_results = []
    for event in ANTITRUST_EVENTS:
        sic2 = event["sic_2digit"]
        yr = event["year"]
        sub = ind[ind["sic_2digit"] == sic2]
        if len(sub) < 5:
            continue

        before = sub[(sub["fiscal_year"] >= yr - 3) & (sub["fiscal_year"] < yr)]
        after = sub[(sub["fiscal_year"] > yr) & (sub["fiscal_year"] <= yr + 3)]

        if before.empty or after.empty:
            continue

        hhi_before = before["hhi_revenue"].mean()
        hhi_after = after["hhi_revenue"].mean()
        roa_before = before["median_roa"].mean()
        roa_after = after["median_roa"].mean()

        result = {
            "event": event["event"],
            "sic_2digit": sic2,
            "year": yr,
            "hhi_before": round(hhi_before, 4),
            "hhi_after": round(hhi_after, 4),
            "hhi_change": round(hhi_after - hhi_before, 4),
            "roa_before": round(roa_before, 4),
            "roa_after": round(roa_after, 4),
            "roa_change": round(roa_after - roa_before, 4),
        }
        event_results.append(result)
        direction = "↓" if result["hhi_change"] < 0 else "↑"
        print(f"  {event['event'][:40]:40s}: HHI {direction} {result['hhi_change']:+.4f}, ROA {result['roa_change']:+.4f}")

    pd.DataFrame(event_results).to_csv(DATA_DIR / "antitrust_events.csv", index=False)

    # Cross-industry: high-concentration industries show more/less competitive dynamics?
    print("\n=== Concentration Level × Competitive Dynamics ===")
    ind_avg = ind.groupby("sic_code").agg(
        mean_hhi=("hhi_revenue", "mean"),
        hhi_trend=("hhi_change", "mean"),
        mean_entry=("entry_count", "mean"),
        mean_roa=("median_roa", "mean"),
    ).dropna()

    if len(ind_avg) > 20:
        ind_avg["high_conc"] = (ind_avg["mean_hhi"] > ind_avg["mean_hhi"].median()).astype(float)
        X = sm.add_constant(ind_avg[["high_conc"]])
        for dep, label in [("mean_entry", "Entry rate"), ("hhi_trend", "HHI trend")]:
            m = sm.OLS(ind_avg[dep], X).fit()
            print(f"  {label}: β(high_conc)={m.params['high_conc']:.4f} (p={m.pvalues['high_conc']:.4f})")

    pd.DataFrame(ind_avg.reset_index()).to_csv(DATA_DIR / "antitrust_effects.csv", index=False)
    print(f"\nSaved: antitrust_events.csv, antitrust_effects.csv")


if __name__ == "__main__":
    run()
