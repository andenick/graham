#!/usr/bin/env python3
"""
S35 G01: Firm biography generator.

For any ticker (or CIK), prints a year-by-year card showing:
  - Style tags active that year
  - Lifecycle stage
  - Trajectory archetype (firm-constant)
  - Key financial highlights

Usage:
  python G01_firm_biography.py AAPL
  python G01_firm_biography.py 0000320193

Outputs to stdout AND to data/biographies/{ticker}.md
"""

from __future__ import annotations

import sys
from pathlib import Path
import pandas as pd
import os
DATA_ROOT = Path(os.environ.get("DATA_ROOT", "data"))

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
BIO_DIR = DATA_DIR / "biographies"
BIO_DIR.mkdir(parents=True, exist_ok=True)
PANEL_PATH = DATA_ROOT / "graham_base.parquet"
STYLES_PATH = Path(__file__).resolve().parents[1] / "S32/data/firm_year_styles.parquet"
LIFECYCLE_PATH = Path(__file__).resolve().parents[1] / "S33/data/lifecycle_composite.parquet"
ARCHETYPES_PATH = Path(__file__).resolve().parents[1] / "S34/data/industry_archetypes.parquet"
ARCH_NAMES_PATH = Path(__file__).resolve().parents[1] / "S34/data/archetype_names.csv"


def lookup(query: str) -> str | None:
    """Resolve ticker or CIK to a 10-digit CIK string."""
    panel = pd.read_parquet(PANEL_PATH)
    panel["cik"] = panel["cik"].astype(str)
    if query.isdigit():
        cik = str(int(query)).zfill(10)
        if cik in panel["cik"].values:
            return cik
    matches = panel[panel["ticker"].str.upper() == query.upper()]
    if len(matches):
        return matches["cik"].iloc[0]
    return None


def biography(cik: str) -> str:
    panel = pd.read_parquet(PANEL_PATH)
    panel["cik"] = panel["cik"].astype(str)
    p = panel[panel.cik == cik].sort_values("fiscal_year")
    if p.empty:
        return f"# CIK {cik}\nNo data."

    name = p["company_name"].iloc[-1]
    ticker = p["ticker"].iloc[-1] if "ticker" in p else "?"
    sector = p["sector"].iloc[-1]
    industry = p["industry"].iloc[-1]

    styles = pd.read_parquet(STYLES_PATH)
    styles["cik"] = styles["cik"].astype(str)
    styles = styles[styles.cik == cik]

    life = pd.read_parquet(LIFECYCLE_PATH)
    life["cik"] = life["cik"].astype(str)
    life = life[life.cik == cik]

    arch = pd.read_parquet(ARCHETYPES_PATH)
    arch["cik"] = arch["cik"].astype(str)
    arch_row = arch[arch.cik == cik]
    arch_label = arch_row["archetype_label"].iloc[0] if len(arch_row) else "n/a"

    arch_names = pd.read_csv(ARCH_NAMES_PATH)
    name_row = arch_names[arch_names.archetype_label == arch_label]
    arch_name = name_row["auto_name"].iloc[0] if len(name_row) else "?"

    style_cols = [c for c in styles.columns if c.startswith("style_")]

    out = []
    out.append(f"# {name} ({ticker}) — Firm Biography\n")
    out.append(f"- **CIK**: {cik}")
    out.append(f"- **Sector**: {sector}")
    out.append(f"- **Industry**: {industry}")
    out.append(f"- **Trajectory archetype**: {arch_label} ({arch_name})")
    out.append(f"- **Years in panel**: {p['fiscal_year'].min()}–{p['fiscal_year'].max()}\n")
    out.append("## Year-by-year tags\n")
    out.append("| Year | Lifecycle | Styles | Revenue ($M) | OpMgn | ROIC | MktCap ($M) |")
    out.append("|------|-----------|--------|--------------|-------|------|-------------|")

    for _, row in p.iterrows():
        yr = int(row["fiscal_year"])
        life_row = life[life.fiscal_year == yr]
        stage = life_row["lifecycle_composite"].iloc[0] if len(life_row) else "?"
        st_row = styles[styles.fiscal_year == yr]
        if len(st_row):
            tags = [c.replace("style_", "") for c in style_cols
                    if int(st_row[c].fillna(0).iloc[0]) == 1]
            mcap = st_row["market_cap_mn"].iloc[0]
            roic = st_row["roic"].iloc[0]
            opmgn = row["operating_margin"]
            rev = row["revenue"] / 1e6 if row["revenue"] else None
            tag_str = ", ".join(tags) if tags else "-"
            out.append(f"| {yr} | {stage} | {tag_str} | "
                      f"{rev:,.0f} | {opmgn*100:.1f}% | {roic*100 if pd.notna(roic) else 0:.1f}% | "
                      f"{mcap:,.0f} |")

    return "\n".join(out)


def main():
    if len(sys.argv) < 2:
        print("Usage: python G01_firm_biography.py <TICKER_or_CIK>")
        sys.exit(1)
    query = sys.argv[1]
    cik = lookup(query)
    if not cik:
        print(f"No firm found for '{query}'")
        sys.exit(2)
    bio = biography(cik)
    out_path = BIO_DIR / f"{query.upper()}.md"
    out_path.write_text(bio, encoding="utf-8")
    print(bio[:2000])
    print(f"\n[G01] Full biography -> {out_path}")


if __name__ == "__main__":
    main()
