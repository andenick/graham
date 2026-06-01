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

> SEC requires a descriptive `User-Agent` header on bulk/API requests — see
> <https://www.sec.gov/os/accessing-edgar-data>.

### Macro / supplementary series (only needed by specific studies)

| Path under `DATA_ROOT` | Source | Link |
|------------------------|--------|------|
| `BEA/data/*` | BEA NIPA & Fixed Assets tables | <https://apps.bea.gov/iTable/> (API key: <https://apps.bea.gov/API/signup/>) |
| `FRED/data/*` | FRED macro series (deflators, rates, trade, Z.1) | <https://fred.stlouisfed.org/> (API key: <https://fred.stlouisfed.org/docs/api/api_key.html>) |
| `BLS/data/*` | BLS employment series | <https://www.bls.gov/developers/> |
| `FFIEC_CALL_REPORTS_DATA/DATA/*` | FFIEC Call Reports | <https://cdr.ffiec.gov/public/> |
| `SEC_13F_DATA/DATA/*` | SEC 13F institutional holdings | <https://www.sec.gov/dera/data/form-13f.html> |
| `SEC/data/frames/*` | SEC XBRL Frames API extracts | <https://www.sec.gov/edgar/sec-api-documentation> |
| `BIS_DATA/DATA/*` | BIS banking statistics | <https://www.bis.org/statistics/> |
| `OECD_BANKING/*` | OECD banking statistics | <https://data-explorer.oecd.org/> |
| `FED_H8_DATA/DATA/*` | Federal Reserve H.8 (assets/liabilities of commercial banks) | <https://www.federalreserve.gov/releases/h8/> |

## Produced artifacts

The `S01` study builds the master panel `graham_base.parquet` (expected at
`$DATA_ROOT/graham_base.parquet`). Later studies read it plus their own
intermediate outputs, which are written under each study's local `data/` and
`figures/` directories inside the repo (gitignored). None of these are committed.
