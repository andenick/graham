#!/usr/bin/env python3
"""
E03: Altman Z-Score — classic bankruptcy predictor.

Z = 1.2(WC/TA) + 1.4(RE/TA) + 3.3(EBIT/TA) + 0.6(MktCap/TL) + 1.0(Rev/TA)
Safe > 2.99, Gray 1.81-2.99, Distress < 1.81
"""

from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base.parquet"


def compute_zscore(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = df.dropna(subset=["total_assets", "total_liabilities"])
    df = df[df["total_assets"] > 0]

    wc = df["current_assets"].fillna(0) - df["current_liabilities"].fillna(0)
    re = df["retained_earnings"].fillna(0)
    ebit = df["operating_income"].fillna(0)
    shares = df["shares_out_bs"].fillna(df["shares_outstanding"])
    mkt_cap = df["close_price"] * shares
    rev = df["revenue"].fillna(0)
    ta = df["total_assets"]
    tl = df["total_liabilities"]

    df["z_wc_ta"] = wc / ta
    df["z_re_ta"] = re / ta
    df["z_ebit_ta"] = ebit / ta
    df["z_mktcap_tl"] = mkt_cap / tl.where(tl > 0)
    df["z_rev_ta"] = rev / ta

    df["z_score"] = (
        1.2 * df["z_wc_ta"] +
        1.4 * df["z_re_ta"] +
        3.3 * df["z_ebit_ta"] +
        0.6 * df["z_mktcap_tl"].fillna(0) +
        1.0 * df["z_rev_ta"]
    )

    df["z_zone"] = "gray"
    df.loc[df["z_score"] > 2.99, "z_zone"] = "safe"
    df.loc[df["z_score"] < 1.81, "z_zone"] = "distress"

    # Annual distribution
    annual = df.groupby("fiscal_year").apply(
        lambda g: pd.Series({
            "n_firms": g["cik"].nunique(),
            "pct_safe": (g["z_zone"] == "safe").mean(),
            "pct_gray": (g["z_zone"] == "gray").mean(),
            "pct_distress": (g["z_zone"] == "distress").mean(),
            "median_z": g["z_score"].median(),
            "mean_z": g["z_score"].mean(),
        })
    ).reset_index()

    return df[["cik", "fiscal_year", "z_score", "z_zone", "z_wc_ta", "z_re_ta",
               "z_ebit_ta", "z_mktcap_tl", "z_rev_ta"]], annual


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    print(f"Loaded {len(df):,} records")

    firm_scores, annual = compute_zscore(df)

    p1 = DATA_DIR / "E03_altman_zscore.csv"
    annual.to_csv(p1, index=False)
    print(f"Saved: {p1} ({len(annual):,} rows)")

    p2 = DATA_DIR / "E03_altman_firm_scores.csv"
    firm_scores.dropna(subset=["z_score"]).to_csv(p2, index=False)
    print(f"Saved: {p2} ({len(firm_scores.dropna(subset=['z_score'])):,} rows)")

    recent = annual[annual["fiscal_year"] >= 2008]
    if not recent.empty:
        print(f"\n--- Altman Z-Score Distribution ---")
        for _, row in recent.iterrows():
            print(f"  {int(row['fiscal_year'])}: Safe={row['pct_safe']:.1%}  Gray={row['pct_gray']:.1%}  "
                  f"Distress={row['pct_distress']:.1%}  Median Z={row['median_z']:.2f}")


if __name__ == "__main__":
    run()
