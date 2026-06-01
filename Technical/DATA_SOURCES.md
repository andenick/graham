# Data Sources & Layout for the Graham Project

All loaders read source data from a single configurable root, `DATA_ROOT`
(set the `DATA_ROOT` environment variable; see the repository `README.md` and
`data/MANIFEST.md`). Paths below are relative to `DATA_ROOT`. All underlying
data is public (primarily SEC EDGAR XBRL company facts, plus BEA/FRED/BLS/FFIEC
series) — see `data/MANIFEST.md` for download links and how to assemble the tree.

## Primary: XBRL company-fundamentals exports

| File | Path (under `DATA_ROOT`) | Approx. size | Description |
|------|--------------------------|--------------|-------------|
| financial_metrics.csv | `XBRL_SUPERDATABASE/DATA/exports/financial_metrics.csv` | 175 MB | 43-column fundamentals for ~16,500 companies (2011-2025) |
| company_registry.csv | `XBRL_SUPERDATABASE/DATA/exports/company_registry.csv` | 1.4 MB | Company metadata: CIK, ticker, name, SIC, sector, industry |
| sp500_constituents.csv | `XBRL_SUPERDATABASE/DATA/universes/sp500_constituents.csv` | 0.1 MB | S&P 500 constituent list |
| sector_aggregates.csv | `XBRL_SUPERDATABASE/DATA/exports/sector_aggregates.csv` | 0.2 MB | Sector-level aggregate financials |
| industry_aggregates.csv | `XBRL_SUPERDATABASE/DATA/exports/industry_aggregates.csv` | 0.6 MB | Industry-level aggregate financials |

## Supplementary: deep history

| File | Path (under `DATA_ROOT`) | Approx. size | Description |
|------|--------------------------|--------------|-------------|
| companyfacts.zip | `XBRL_SUPERDATABASE/DATA/companyfacts.zip` | 1.3 GB | Raw SEC EDGAR company facts (~19,000 companies, 2008+) |

Additional macro series consumed by some steps live under `DATA_ROOT` in
`BEA/data`, `FRED/data`, `BLS/data`, `FFIEC_CALL_REPORTS_DATA/DATA`,
`SEC_13F_DATA/DATA`, `BIS_DATA/DATA`, `OECD_BANKING`, `FED_H8_DATA/DATA`, and
`SEC/data` — all reconstructable from the public sources in `data/MANIFEST.md`.

## Schema: financial_metrics.csv (43 columns)

**Income Statement**: revenue, cost_of_revenue, gross_profit, operating_expenses, operating_income, interest_expense, income_before_tax, income_tax_expense, net_income
**Balance Sheet**: total_assets, current_assets, cash_and_equivalents, total_liabilities, current_liabilities, long_term_debt, stockholders_equity, retained_earnings
**Per Share**: eps_basic, eps_diluted, shares_outstanding, dividends_per_share
**Cash Flow**: operating_cash_flow, investing_cash_flow, financing_cash_flow, capital_expenditures, depreciation_amortization, free_cash_flow
**Banking**: net_interest_income, provision_for_loan_losses, loans_net, deposits, tier1_capital_ratio
**Computed Ratios**: gross_margin, operating_margin, net_margin, roe, roa, current_ratio, debt_to_equity

## Merge Key
All sources join on **CIK** (SEC Central Index Key, zero-padded 10-digit string).
