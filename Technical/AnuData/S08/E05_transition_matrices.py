#!/usr/bin/env python3
"""
E05: Transition Matrices — profit rate mobility between quartiles.

How sticky are profitability positions? Do firms move between quartiles
or stay locked in?
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"
BASE = Path(__file__).parent.parent / "S01" / "data" / "graham_base.parquet"
MIN_YEAR = 2008


def compute_transitions(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = df[df["fiscal_year"] >= MIN_YEAR].dropna(subset=["roa"])
    df = df[df["sector"] != "Unknown"]

    # Assign profit rate quartiles per year
    df["roa_q"] = df.groupby("fiscal_year")["roa"].transform(
        lambda x: pd.qcut(x, 4, labels=["Q1_low", "Q2", "Q3", "Q4_high"], duplicates="drop")
    )
    df = df.dropna(subset=["roa_q"])

    # Year-to-year transitions
    df = df.sort_values(["cik", "fiscal_year"])
    df["next_q"] = df.groupby("cik")["roa_q"].shift(-1)
    df["next_year"] = df.groupby("cik")["fiscal_year"].shift(-1)
    transitions = df.dropna(subset=["next_q"])
    transitions = transitions[transitions["next_year"] == transitions["fiscal_year"] + 1]

    # Decade bins
    transitions["decade"] = (transitions["fiscal_year"] // 10 * 10).astype(str) + "s"

    # Transition matrix by decade
    results = []
    for decade in sorted(transitions["decade"].unique()):
        sub = transitions[transitions["decade"] == decade]
        matrix = pd.crosstab(sub["roa_q"], sub["next_q"], normalize="index")
        for from_q in matrix.index:
            for to_q in matrix.columns:
                results.append({
                    "decade": decade,
                    "from_quartile": str(from_q),
                    "to_quartile": str(to_q),
                    "probability": round(matrix.loc[from_q, to_q], 4),
                    "n_transitions": int(len(sub[(sub["roa_q"] == from_q) & (sub["next_q"] == to_q)])),
                })

    # Overall matrix
    matrix_all = pd.crosstab(transitions["roa_q"], transitions["next_q"], normalize="index")
    for from_q in matrix_all.index:
        for to_q in matrix_all.columns:
            results.append({
                "decade": "all",
                "from_quartile": str(from_q),
                "to_quartile": str(to_q),
                "probability": round(matrix_all.loc[from_q, to_q], 4),
                "n_transitions": int(len(transitions[(transitions["roa_q"] == from_q) & (transitions["next_q"] == to_q)])),
            })

    # Persistence stats
    persistence = transitions.groupby("roa_q").apply(
        lambda g: (g["roa_q"] == g["next_q"]).mean()
    ).reset_index()
    persistence.columns = ["quartile", "persistence_rate"]

    return pd.DataFrame(results), persistence


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(BASE)
    print(f"Loaded {len(df):,} records")

    transitions, persistence = compute_transitions(df)

    p1 = DATA_DIR / "E05_transitions.csv"
    transitions.to_csv(p1, index=False)
    print(f"Saved: {p1} ({len(transitions):,} rows)")

    p2 = DATA_DIR / "E05_persistence.csv"
    persistence.to_csv(p2, index=False)
    print(f"Saved: {p2}")

    print(f"\n--- Overall Transition Matrix ---")
    overall = transitions[transitions["decade"] == "all"].pivot(
        index="from_quartile", columns="to_quartile", values="probability"
    )
    print(overall.to_string())

    print(f"\n--- Persistence Rates ---")
    for _, row in persistence.iterrows():
        print(f"  {row['quartile']:10s}: {row['persistence_rate']:.1%} stay in same quartile")


if __name__ == "__main__":
    run()
