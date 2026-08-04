#!/usr/bin/env python3
"""
L01_build_xbrl_db: Extract ALL XBRL data from SEC EDGAR companyfacts.zip into DuckDB.

OPTIONAL alternative to the canonical base-panel builder, L01_load_xbrl.py.
Both write graham_base.parquet; L01_load_xbrl.py is the one the rest of the
pipeline assumes. Run this instead only if you also want the complete
fact-level DuckDB database to query directly. See the build chain in README.md.

Produces graham_xbrl.duckdb with:
  - facts: ~294M rows (every XBRL observation, all taxonomies, all forms)
  - companies: ~17K rows with tickers + sectors
  - concepts: ~8K rows with coverage stats
  - annual_panel: materialized table (backward-compatible with graham_base.parquet)

Runtime: ~15-20 minutes. Disk: ~2-4 GB.
"""

import json
import time
import zipfile
from pathlib import Path

import duckdb
import pandas as pd
import os
DATA_ROOT = Path(os.environ.get("DATA_ROOT", "data"))

XBRL_ROOT = DATA_ROOT / "XBRL_SUPERDATABASE/DATA"
COMPANYFACTS_PATH = XBRL_ROOT / "companyfacts.zip"
TICKERS_PATH = DATA_ROOT / "XBRL_SUPERDATABASE/manifests/company_tickers_cache.json"
SECTOR_PATH = XBRL_ROOT / "groupings" / "sector_groupings.csv"
INDUSTRY_PATH = XBRL_ROOT / "groupings" / "industry_groupings.csv"
SP500_PATH = XBRL_ROOT / "universes" / "sp500_constituents.csv"
METRICS_PATH = XBRL_ROOT / "exports" / "financial_metrics.csv"

DATA_DIR = Path(__file__).parent / "data"
DB_PATH = DATA_DIR / "graham_xbrl.duckdb"
PARQUET_PATH = DATA_DIR / "graham_base.parquet"
PRICES_PATH = DATA_DIR / "annual_prices.parquet"
FRED_PATH = DATA_DIR / "fred_macro.parquet"

BATCH_SIZE = 50_000


def create_schema(con: duckdb.DuckDBPyConnection):
    con.execute("DROP TABLE IF EXISTS facts")
    con.execute("DROP TABLE IF EXISTS companies")
    con.execute("DROP TABLE IF EXISTS concepts")
    con.execute("DROP TABLE IF EXISTS annual_panel")

    con.execute("""
        CREATE TABLE facts (
            cik TEXT,
            taxonomy TEXT,
            concept TEXT,
            label TEXT,
            unit TEXT,
            period_end DATE,
            period_start DATE,
            fiscal_year INT,
            value DOUBLE,
            form TEXT,
            filed DATE,
            fp TEXT
        )
    """)

    con.execute("""
        CREATE TABLE companies (
            cik TEXT PRIMARY KEY,
            entity_name TEXT,
            ticker TEXT,
            sic_code TEXT,
            sector TEXT,
            industry TEXT,
            subsector TEXT,
            first_filing DATE,
            last_filing DATE,
            n_facts INT
        )
    """)

    con.execute("""
        CREATE TABLE concepts (
            concept TEXT,
            taxonomy TEXT,
            label TEXT,
            n_companies INT,
            n_observations INT,
            coverage FLOAT,
            PRIMARY KEY (concept, taxonomy)
        )
    """)


def extract_all_facts(con: duckdb.DuckDBPyConnection):
    """Extract every fact from every company in companyfacts.zip."""
    print(f"Extracting ALL facts from {COMPANYFACTS_PATH} ...")
    t0 = time.time()

    batch = []
    total_facts = 0
    companies_processed = 0
    companies_with_data = 0
    company_rows = []

    with zipfile.ZipFile(COMPANYFACTS_PATH, "r") as zf:
        entries = [e for e in zf.namelist() if e.endswith(".json")]
        print(f"  ZIP entries: {len(entries):,}")

        for entry in entries:
            cik_str = entry.replace("CIK", "").replace(".json", "").zfill(10)

            try:
                with zf.open(entry) as f:
                    raw = f.read()
                    if len(raw) < 50:
                        companies_processed += 1
                        continue
                    data = json.loads(raw)
            except (json.JSONDecodeError, KeyError):
                companies_processed += 1
                continue

            entity_name = data.get("entityName", "")
            facts_section = data.get("facts", {})
            company_fact_count = 0

            for taxonomy, concepts in facts_section.items():
                for concept, info in concepts.items():
                    label = info.get("label", "")
                    for unit, observations in info.get("units", {}).items():
                        for obs in observations:
                            end_str = obs.get("end")
                            start_str = obs.get("start")
                            filed_str = obs.get("filed")

                            try:
                                val = float(obs.get("val", ""))
                            except (ValueError, TypeError):
                                continue

                            try:
                                fy = int(end_str[:4]) if end_str else None
                            except (ValueError, TypeError):
                                fy = None

                            batch.append((
                                cik_str, taxonomy, concept, label, unit,
                                end_str, start_str, fy, val,
                                obs.get("form", ""), filed_str, obs.get("fp", "")
                            ))
                            company_fact_count += 1

                            if len(batch) >= BATCH_SIZE:
                                con.executemany(
                                    "INSERT INTO facts VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                                    batch
                                )
                                total_facts += len(batch)
                                batch.clear()

            if company_fact_count > 0:
                companies_with_data += 1
                company_rows.append((cik_str, entity_name))

            companies_processed += 1
            if companies_processed % 1000 == 0:
                elapsed = time.time() - t0
                rate = companies_processed / elapsed
                eta = (len(entries) - companies_processed) / rate
                print(f"  {companies_processed:,}/{len(entries):,} companies "
                      f"({total_facts + len(batch):,} facts, "
                      f"{elapsed:.0f}s elapsed, ~{eta:.0f}s remaining)")

    # Flush remaining batch
    if batch:
        con.executemany("INSERT INTO facts VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", batch)
        total_facts += len(batch)

    elapsed = time.time() - t0
    print(f"\n  Extraction complete: {total_facts:,} facts from {companies_with_data:,} companies in {elapsed:.0f}s")

    # Insert company stubs
    for cik, name in company_rows:
        con.execute(
            "INSERT OR IGNORE INTO companies (cik, entity_name) VALUES (?, ?)",
            [cik, name]
        )

    return total_facts, companies_with_data


def build_indexes(con: duckdb.DuckDBPyConnection):
    print("Building indexes ...")
    t0 = time.time()
    con.execute("CREATE INDEX IF NOT EXISTS idx_facts_cik_year ON facts(cik, fiscal_year)")
    con.execute("CREATE INDEX IF NOT EXISTS idx_facts_concept ON facts(concept)")
    con.execute("CREATE INDEX IF NOT EXISTS idx_facts_taxonomy ON facts(taxonomy)")
    con.execute("CREATE INDEX IF NOT EXISTS idx_facts_form ON facts(form)")
    print(f"  Indexes built in {time.time() - t0:.0f}s")


def populate_concepts(con: duckdb.DuckDBPyConnection):
    print("Populating concepts table ...")
    total_companies = con.execute("SELECT COUNT(DISTINCT cik) FROM facts").fetchone()[0]
    con.execute(f"""
        INSERT INTO concepts
        SELECT concept, taxonomy,
               MAX(label) as label,
               COUNT(DISTINCT cik) as n_companies,
               COUNT(*) as n_observations,
               COUNT(DISTINCT cik) * 1.0 / {total_companies} as coverage
        FROM facts
        GROUP BY concept, taxonomy
    """)
    n = con.execute("SELECT COUNT(*) FROM concepts").fetchone()[0]
    print(f"  {n:,} concepts cataloged")


def enrich_companies(con: duckdb.DuckDBPyConnection):
    print("Enriching companies with tickers + sectors ...")

    # Tickers
    with open(TICKERS_PATH) as f:
        tickers_raw = json.load(f)
    for v in tickers_raw.values():
        cik = str(v.get("cik_str", "")).zfill(10)
        ticker = v.get("ticker", "")
        if ticker:
            con.execute("UPDATE companies SET ticker = ? WHERE cik = ? AND ticker IS NULL", [ticker, cik])

    # Sectors from sector_groupings + industry_groupings + sp500
    sg = pd.read_csv(SECTOR_PATH, dtype={"cik": str})
    sg["cik"] = sg["cik"].str.zfill(10)
    for _, row in sg.iterrows():
        if row.get("sector_group") and row["sector_group"] != "Unknown":
            con.execute("UPDATE companies SET sector = ? WHERE cik = ? AND (sector IS NULL OR sector = 'Unknown')",
                       [row["sector_group"], row["cik"]])

    ig = pd.read_csv(INDUSTRY_PATH, dtype={"cik": str})
    ig["cik"] = ig["cik"].str.zfill(10)
    for _, row in ig.iterrows():
        if row.get("sector") and row["sector"] != "Unknown":
            con.execute("UPDATE companies SET sector = COALESCE(NULLIF(sector,'Unknown'), ?), industry = ?, sic_code = ? WHERE cik = ?",
                       [row["sector"], row.get("industry", ""), str(row.get("sic_code", "")), row["cik"]])

    sp = pd.read_csv(SP500_PATH)
    sp["cik"] = sp["cik"].astype(str).str.zfill(10)
    for _, row in sp.iterrows():
        con.execute("UPDATE companies SET sector = ?, ticker = COALESCE(ticker, ?) WHERE cik = ?",
                   [row.get("gics_sector", ""), row.get("symbol", ""), row["cik"]])

    # Filing stats
    con.execute("""
        UPDATE companies SET
            first_filing = (SELECT MIN(filed) FROM facts WHERE facts.cik = companies.cik),
            last_filing = (SELECT MAX(filed) FROM facts WHERE facts.cik = companies.cik),
            n_facts = (SELECT COUNT(*) FROM facts WHERE facts.cik = companies.cik)
    """)

    stats = con.execute("""
        SELECT COUNT(*) as total,
               SUM(CASE WHEN ticker IS NOT NULL THEN 1 ELSE 0 END) as with_ticker,
               SUM(CASE WHEN sector IS NOT NULL AND sector != 'Unknown' THEN 1 ELSE 0 END) as with_sector
        FROM companies
    """).fetchone()
    print(f"  Companies: {stats[0]:,} total, {stats[1]:,} with ticker, {stats[2]:,} with sector")


def build_annual_panel(con: duckdb.DuckDBPyConnection):
    """Build the annual panel with the top ~200 most common concepts as columns."""
    print("Building annual panel ...")

    # Get top concepts by coverage (annual filings only)
    top = con.execute("""
        SELECT concept, COUNT(DISTINCT cik) as n_cos
        FROM facts
        WHERE form IN ('10-K', '10-K/A', '20-F') AND fp = 'FY'
          AND fiscal_year BETWEEN 1980 AND 2026
        GROUP BY concept
        HAVING n_cos >= 500
        ORDER BY n_cos DESC
        LIMIT 200
    """).fetchdf()

    print(f"  Pivoting {len(top)} concepts into columns ...")

    # Build dynamic PIVOT SQL
    case_clauses = []
    for _, row in top.iterrows():
        safe_name = row["concept"]
        case_clauses.append(
            f"MAX(CASE WHEN concept='{safe_name}' THEN value END) AS \"{safe_name}\""
        )

    pivot_sql = f"""
        CREATE TABLE annual_panel AS
        WITH deduped AS (
            SELECT cik, concept, fiscal_year, value,
                   ROW_NUMBER() OVER (PARTITION BY cik, concept, fiscal_year
                                      ORDER BY filed DESC) AS rn
            FROM facts
            WHERE form IN ('10-K', '10-K/A', '20-F')
              AND fp = 'FY'
              AND fiscal_year BETWEEN 1980 AND 2026
        )
        SELECT d.cik, d.fiscal_year,
               c.entity_name, c.ticker, c.sector, c.industry, c.sic_code,
               {', '.join(case_clauses)}
        FROM deduped d
        LEFT JOIN companies c ON d.cik = c.cik
        WHERE d.rn = 1
        GROUP BY d.cik, d.fiscal_year,
                 c.entity_name, c.ticker, c.sector, c.industry, c.sic_code
    """

    con.execute("DROP TABLE IF EXISTS annual_panel")
    con.execute(pivot_sql)

    stats = con.execute("SELECT COUNT(*), COUNT(DISTINCT cik) FROM annual_panel").fetchone()
    print(f"  Annual panel: {stats[0]:,} rows, {stats[1]:,} companies, {len(top) + 7} columns")

    return len(top)


def merge_prices_and_fred(con: duckdb.DuckDBPyConnection):
    """Merge market prices and FRED macro into annual_panel."""
    if PRICES_PATH.exists():
        print("Merging prices ...")
        prices = pd.read_parquet(PRICES_PATH)
        con.execute("CREATE TEMP TABLE _prices AS SELECT * FROM prices")
        con.execute("""
            ALTER TABLE annual_panel ADD COLUMN IF NOT EXISTS close_price DOUBLE
        """)
        con.execute("""
            UPDATE annual_panel SET close_price = p.close_price
            FROM _prices p
            WHERE annual_panel.ticker = p.ticker AND annual_panel.fiscal_year = p.fiscal_year
        """)
        n = con.execute("SELECT COUNT(*) FROM annual_panel WHERE close_price IS NOT NULL").fetchone()[0]
        print(f"  Price coverage: {n:,} rows")

    if FRED_PATH.exists():
        print("Merging FRED macro ...")
        macro = pd.read_parquet(FRED_PATH)
        for col in macro.columns:
            if col == "year":
                continue
            con.execute(f"ALTER TABLE annual_panel ADD COLUMN IF NOT EXISTS \"{col}\" DOUBLE")
        con.execute("CREATE TEMP TABLE _fred AS SELECT * FROM macro")
        for col in macro.columns:
            if col == "year":
                continue
            con.execute(f"""
                UPDATE annual_panel SET \"{col}\" = f.\"{col}\"
                FROM _fred f WHERE annual_panel.fiscal_year = f.year
            """)
        print(f"  FRED columns: {[c for c in macro.columns if c != 'year']}")


def export_parquet(con: duckdb.DuckDBPyConnection):
    """Export annual_panel to parquet for backward compatibility."""
    con.execute(f"COPY annual_panel TO '{PARQUET_PATH}' (FORMAT PARQUET)")
    size_mb = PARQUET_PATH.stat().st_size / 1024 / 1024
    print(f"Exported: {PARQUET_PATH} ({size_mb:.1f} MB)")


def print_summary(con: duckdb.DuckDBPyConnection):
    print("\n" + "=" * 60)
    print("GRAHAM XBRL DATABASE — SUMMARY")
    print("=" * 60)

    facts_n = con.execute("SELECT COUNT(*) FROM facts").fetchone()[0]
    companies_n = con.execute("SELECT COUNT(*) FROM companies").fetchone()[0]
    concepts_n = con.execute("SELECT COUNT(*) FROM concepts").fetchone()[0]
    panel_n = con.execute("SELECT COUNT(*) FROM annual_panel").fetchone()[0]

    print(f"  facts table:        {facts_n:>15,} rows")
    print(f"  companies table:    {companies_n:>15,} rows")
    print(f"  concepts table:     {concepts_n:>15,} rows")
    print(f"  annual_panel table: {panel_n:>15,} rows")

    tax = con.execute("SELECT taxonomy, COUNT(*) FROM facts GROUP BY taxonomy ORDER BY COUNT(*) DESC").fetchdf()
    print(f"\n  Facts by taxonomy:")
    for _, row in tax.iterrows():
        print(f"    {row['taxonomy']:15s} {row['count_star()']:>12,}")

    forms = con.execute("SELECT form, COUNT(*) FROM facts GROUP BY form ORDER BY COUNT(*) DESC LIMIT 10").fetchdf()
    print(f"\n  Top filing types:")
    for _, row in forms.iterrows():
        print(f"    {row['form']:15s} {row['count_star()']:>12,}")

    yr = con.execute("SELECT MIN(fiscal_year), MAX(fiscal_year) FROM facts WHERE fiscal_year BETWEEN 1980 AND 2026").fetchone()
    print(f"\n  Year range: {yr[0]} - {yr[1]}")

    db_size = DB_PATH.stat().st_size / 1024 / 1024 / 1024
    print(f"  Database size: {db_size:.2f} GB")


def run():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    if DB_PATH.exists():
        DB_PATH.unlink()
        print(f"Removed existing {DB_PATH}")

    con = duckdb.connect(str(DB_PATH))

    try:
        create_schema(con)
        total_facts, n_companies = extract_all_facts(con)
        build_indexes(con)
        populate_concepts(con)
        enrich_companies(con)
        n_cols = build_annual_panel(con)
        merge_prices_and_fred(con)
        export_parquet(con)
        print_summary(con)
    finally:
        con.close()

    print(f"\nDone. Database: {DB_PATH}")
    print(f"Parquet (backward-compatible): {PARQUET_PATH}")


if __name__ == "__main__":
    run()
