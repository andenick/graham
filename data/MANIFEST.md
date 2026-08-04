# Data Manifest

This repository ships **code only**. No data is included. All inputs are **public**
and reconstructable from the sources below. Point the code at your assembled data
tree by setting the `DATA_ROOT` environment variable (default: `./data`).

All paths below are relative to `$DATA_ROOT`. The schema of the primary panel is
documented in `Technical/DATA_SOURCES.md`.

## Required inputs

### Primary — SEC EDGAR XBRL fundamentals

The core panel is built from SEC EDGAR XBRL company facts. SEC company facts are
public and free.

| Path under `DATA_ROOT` | What it is | How to obtain |
|------------------------|-----------|---------------|
| `XBRL_SUPERDATABASE/DATA/companyfacts.zip` | Raw SEC EDGAR company facts (all filers) | Bulk download: <https://www.sec.gov/Archives/edgar/daily-index/xbrl/companyfacts.zip> |
| `XBRL_SUPERDATABASE/DATA/exports/financial_metrics.csv` | Tidied 43-column firm-year fundamentals | Derived from `companyfacts.zip` (the `S01` loaders build this) |
| `XBRL_SUPERDATABASE/DATA/exports/company_registry.csv` | CIK ↔ ticker ↔ name ↔ SIC ↔ sector/industry | SEC ticker map (<https://www.sec.gov/files/company_tickers.json>) + SIC from filings |
| `XBRL_SUPERDATABASE/DATA/universes/sp500_constituents.csv` | S&P 500 constituent list | Public constituent lists (e.g. Wikipedia / index provider) |
| `XBRL_SUPERDATABASE/DATA/groupings/*.csv` | Sector / industry groupings (SIC-based) | SIC code tables: <https://www.sec.gov/info/edgar/siccodes.htm> |
| `XBRL_SUPERDATABASE/manifests/company_tickers_cache.json` | Cached SEC ticker map | <https://www.sec.gov/files/company_tickers.json> |
| `XBRL_SUPERDATABASE/DATA/reference/unified_bank_crosswalk.csv` | CIK ↔ RSSDID ↔ FDIC CERT crosswalk, used by `S17/L07j_ffiec_deep.py` to join SEC filers to FFIEC bank records | Build it yourself: join the FFIEC CDR institution list (<https://cdr.ffiec.gov/public/>) and the FDIC BankFind institutions API (<https://banks.data.fdic.gov/docs/>) to the SEC ticker map by institution name + state. Columns consumed: `cik`, `rssdid`, `cert`. If absent, `L07j` skips the crosswalk join. |
| `SEC/data/frames/frames_annual_2019_2024.csv` | Flattened SEC XBRL **Frames API** extract, one row per (CIK, concept, fiscal year, value), used by `S01/L01k_compustat_crosswalk.py` | Query the Frames API once per concept/period and concatenate: `https://data.sec.gov/api/xbrl/frames/us-gaap/{concept}/USD/CY{year}.json` — see <https://www.sec.gov/edgar/sec-api-documentation>. Concepts required are listed in `L01k`'s `CONCEPT_MAP`. |

> SEC requires a descriptive `User-Agent` header on bulk/API requests — see
> <https://www.sec.gov/os/accessing-edgar-data>. Set it via the `SEC_USER_AGENT`
> environment variable (see `.env.example`); use your own contact address.

### Macro / supplementary series (only needed by specific studies)

| Path under `DATA_ROOT` | Source | Link |
|------------------------|--------|------|
| `BEA/data/*` | BEA NIPA & Fixed Assets tables — see the named tables below | <https://apps.bea.gov/iTable/> (API key: <https://apps.bea.gov/API/signup/>) |
| `FRED/data/*` | FRED macro series (deflators, rates, trade, Z.1) | <https://fred.stlouisfed.org/> (API key: <https://fred.stlouisfed.org/docs/api/api_key.html>) |
| `BLS/data/*` | BLS employment series | <https://www.bls.gov/developers/> |
| `FFIEC_CALL_REPORTS_DATA/DATA/*` | FFIEC Call Reports | <https://cdr.ffiec.gov/public/> |
| `SEC_13F_DATA/DATA/*` | SEC 13F institutional holdings | <https://www.sec.gov/dera/data/form-13f.html> |
| `SEC/data/frames/*` | SEC XBRL Frames API extracts | <https://www.sec.gov/edgar/sec-api-documentation> |
| `BIS_DATA/DATA/*` | BIS banking statistics | <https://www.bis.org/statistics/> |
| `OECD_BANKING/*` | OECD banking statistics | <https://data-explorer.oecd.org/> |
| `FED_H8_DATA/DATA/*` | Federal Reserve H.8 (assets/liabilities of commercial banks) | <https://www.federalreserve.gov/releases/h8/> |

#### Named files inside those wildcards

Two studies read specific files rather than a whole directory:

| Path under `DATA_ROOT` | What it is | How to obtain |
|------------------------|-----------|---------------|
| `FED_H8_DATA/DATA/sector_snapshot.csv` | One row per bank-credit category from the H.8 release (loans by sector), read by `S14/H11_minsky_endogenous.py` | Download the H.8 data CSV from <https://www.federalreserve.gov/releases/h8/> (or the "Data Download Program" at <https://www.federalreserve.gov/datadownload/Choose.aspx?rel=H8>) and save the sector-level snapshot under this name. If absent, `H11` runs without the H.8 overlay. |

#### BEA NIPA tables by name

`S01/L01g_financial_va.py` and the `S18` macro chain need two specific NIPA tables.
Download each as CSV from the BEA iTable link above (or the BEA API) and drop it in
`BEA/data/`:

| NIPA table | Title | Used by |
|---|---|---|
| **T11200** (Table 1.12) | National Income by Type of Income | `S01/L01g_financial_va.py`, `S18/M01_panel_to_gdp.py` |
| **T50100** (Table 5.1) | Saving and Investment by Sector | `S18/M01_panel_to_gdp.py`, `S18/M03_fixed_assets.py` |

**Filenames are matched by table id, not by exact name.** Any CSV in `BEA/data/`
whose filename contains `T11200` / `T50100` is picked up (the most recently
modified one wins), so a file saved straight from BEA as
`nipa_T11200_A_1929_2025.csv` works as-is — no particular prefix or date stamp is
required.

### Web APIs called directly (no local file)

| API | What it is | Used by | Notes |
|---|---|---|---|
| SEC EDGAR submissions | State of incorporation per CIK | `S12/H02_geographic_concentration.py` | <https://data.sec.gov/submissions/CIK##########.json>; needs `SEC_USER_AGENT` |
| SEC EDGAR full-text search | 13F filing lookup | `S07/L07o_13f_holdings.py` | <https://efts.sec.gov/LATEST/search-index>; needs `SEC_USER_AGENT` |
| SEC company tickers | CIK ↔ ticker map | `S01/L01f_enrich_tickers.py` | <https://www.sec.gov/files/company_tickers.json>; needs `SEC_USER_AGENT` |
| **PatentsView** | USPTO patent counts by assignee | `S07/L07m_patents.py` | <https://api.patentsview.org/patents/query> — public USPTO-funded API. Registration and an API key are now required for the current endpoint (<https://search.patentsview.org/>); the legacy endpoint this script targets may reject unauthenticated calls. Documentation: <https://patentsview.org/apis/api-endpoints>. |

## Produced artifacts

The `S01` study builds the master panel `graham_base.parquet` (expected at
`$DATA_ROOT/graham_base.parquet`). Later studies read it plus their own
intermediate outputs, which are written under each study's local `data/` and
`figures/` directories inside the repo (gitignored). None of these are committed.
