# Graham — Securities Analysis & Political Economy

## Overview
Institutional political economy analysis of corporations, public markets, and the economy using SEC EDGAR filing data. Named for Benjamin Graham's pioneering work in systematic securities analysis — the project uses his analytical rigor but applies it to understanding the structure and dynamics of American capitalism, not stock selection.

The core asset is an XBRL fundamentals panel built from SEC EDGAR company facts. The study panel (`S01/data/graham_base_clean.parquet`, December 2026 build from SEC company facts downloaded 2026-12-19) has 15,041 companies, 128,274 firm-years and 94 columns, spanning fiscal years 1980-2026; fiscal 2026 is partial. It is assembled entirely from public sources (see `data/MANIFEST.md`).

**How dense is that panel?** Read the headline with its qualifier: only **13 of the 80 columns
exceed 90% coverage**, and the panel is far thinner at the early end than the 1983-2025 span
suggests. The dense core is **2008 onward** (the SEC company-facts era; the tidied primary export
begins in 2011). The pre-2008 tail is roughly 2,500 firm-years backfilled from company facts, with
about **0.8% coverage on `total_assets`** — usable for a handful of long income-statement series,
not for balance-sheet work. Most analyses in this repository therefore set `MIN_YEAR = 2008`.
Per-column coverage is reported by `S01/V01_validate_panel.py`.

## Setup

1. **Install dependencies** (Python 3.10+):
   ```
   pip install -r requirements.txt
   ```
2. **Point the code at your data** by setting `DATA_ROOT` to the directory that holds
   the source data tree (see `data/MANIFEST.md` for the expected layout and public
   download links). All loaders read from `$DATA_ROOT`; the default is `./data`.
   ```
   export DATA_ROOT=/path/to/your/data      # Windows: set DATA_ROOT=C:\path\to\data
   ```
3. **Bring your own API keys** (both free) for the steps that fetch live series:
   - **FRED** — get a free key at <https://fred.stlouisfed.org/docs/api/api_key.html>, then set `FRED_API_KEY`.
   - **BEA** — get a free key at <https://apps.bea.gov/API/signup/>, then set `BEA_API_KEY`.

4. **Set your SEC contact string.** SEC EDGAR's [fair-access policy](https://www.sec.gov/os/accessing-edgar-data)
   requires every request to carry a descriptive `User-Agent` with a real contact address.
   The steps that call EDGAR directly read it from `SEC_USER_AGENT`:
   ```
   export SEC_USER_AGENT="Graham/1.0 you@example.com"
   ```
   Use **your own** address — SEC rate-limiting and abuse enforcement follow this value.
   If it is unset, those steps emit a `RuntimeWarning` and send a placeholder that SEC may throttle.

   Copy `.env.example` to `.env` and fill in your values, or export them in your shell.
5. **Check your setup.** Run `python scripts/check_setup.py`. It prints `OK` or `MISSING <name>`
   (with how to fix it) for every variable in `.env.example` and exits 1 if `DATA_ROOT` is
   missing. `paths.py` is the one module that resolves `DATA_ROOT` (command line, environment,
   `.env`, then `./data`).
6. **Run** the pipeline in order — see [Build chain](#build-chain) below for the full
   sequence and what each step produces.

## Licence and citation

Dual-licensed: **MIT** for the code, **CC BY 4.0** for data outputs, figures and
documentation produced by this project. Upstream data sources (SEC EDGAR, FRED, BEA and
the rest) retain their own terms. See [`LICENSE`](LICENSE) and [`LICENSES.md`](LICENSES.md).

If you use this work, cite it using [`CITATION.cff`](CITATION.cff).

## Research Questions
- How do profit rates vary across sectors and over time? Is there equalization?
- What do concentration patterns reveal about market structure?
- How have capital accumulation, leverage, and financialization evolved?
- What is the relationship between firm size, profitability, and survival?
- How do cash flow patterns differ between productive and financial sectors?
- What can balance sheet dynamics tell us about business cycle mechanics?

## Data
- **Primary**: XBRL fundamentals export (~175 MB financial_metrics.csv, ~16,548 companies)
- **Balance sheet**: companyfacts.zip (2M+ facts from 19,132 SEC EDGAR filers, 2008+)
- **Prices**: yfinance annual close prices (50,725 price-years, 5,540 tickers, 2014-2025)
- **Sector**: 3-source classification (sector_groupings + industry_groupings + S&P 500 GICS), 92.1% coverage

## Structure

Only `Technical/` is committed — this repository ships code, not data:

- **`Technical/AnuData/`** — all pipeline and analysis scripts, organized into numbered
  study directories, plus `project_registry.json` and `export_outputs.py`.
- **`Technical/DATA_SOURCES.md`** — the SEC/macro data layout expected under `DATA_ROOT`.
- **`data/MANIFEST.md`** — every input, what it is, and where to download it.

Two directories are referenced by the code but **not** part of the repository, because they
hold data rather than code and are gitignored:

- **`$DATA_ROOT`** (default `./data`) — the source data tree you assemble yourself from
  `data/MANIFEST.md`. Nothing here is committed.
- **`Outputs/`** — created at the repository root by `Technical/AnuData/export_outputs.py`
  when you run it. It does not exist in a fresh clone; the script creates it.

Each study also writes its own intermediate `data/` and `figures/` directories in place
(e.g. `Technical/AnuData/S02/data/`). Those are gitignored too.

## Pipeline architecture

Scripts live in numbered **study directories** — `S01`, `S02`, … `S35`. A study is one
coherent block of work: `S01` builds the panel, every later study reads it and answers one
family of questions. Within a study, the filename prefix marks the kind of step:

| Prefix | Meaning |
|---|---|
| `L` | **Load** — fetch or ingest an input |
| `P` | **Process** — transform or screen |
| `M` | **Map / model** — macro mapping and structural models |
| `A` `B` `C` `D` `E` `F` `G` `H` `J` `K` `Q` `R` `T` `W` `X` `Y` | **Analysis** — a lettered series scoped to its study |
| `V` | **Validate** — data-quality reporting |

The letter series are per-study, so `S10/F01` (an analysis) and `S06/F01` (a figure) are
unrelated files. `S06` is the plotting layer: its scripts read the CSVs that the analysis
studies write. There is no `S09` — the number was skipped when the studies were laid out
and never used; nothing is missing.

("AnuData" in the directory name is the author's internal name for this
script-organization convention. It carries no meaning for a reader of this repository and
is retained only because renaming the directory would rewrite every path in ~200 files.)

### The 34 studies

All study directories in the tree, with the number of Python files in each. Studies marked
**README** carry their own detailed documentation in the study directory.

| Study | Files | What it does |
|---|---|---|
| S01 | 15 | **Data infrastructure** — build, clean, enrich and validate the firm-year panel (see [Build chain](#build-chain)) |
| S02 | 8 | Profitability & distribution — profit rates, markups, tax incidence, surplus, financial vs non-financial |
| S03 | 6 | Capital & investment — investment drought, buybacks, cash hoarding, leverage cycles, intangibles |
| S04 | 7 | Structure & dynamics — concentration, zombie firms, financialization, size distribution, turbulence |
| S05 | 20 | Deep dives — dispersion decomposition, TCJA windfall, superstar persistence, accumulation regimes, fragility |
| S06 | 15 | **Visualization** — 14 figure scripts (`F01`-`F08`, `F17`-`F22`) plus a shared `style.py`; plots S02-S10 outputs |
| S07 | 8 | Data acquisition — employees, monthly prices/betas, Treasury yields, patents, exec comp, 13F, BLS, 10-K segments |
| S08 | 6 | Advanced analytics — DuPont, cash conversion, Altman Z, survival, transition matrices, panel regressions |
| S10 | 7 | Cash flow & cost of capital — FCF quality, capex anatomy, debt structure, WACC, credit spreads, MEC schedule |
| S11 | 5 | Synthesis — hollow corporations, zombie survival, Shaikh real competition (informal and formal), inequality |
| S12 | 4 | Structural & institutional — corporate genealogy, geographic concentration, SIC migration, auditor quality |
| S13 | 2 | Labor & distribution — implied labor share, stock-based compensation |
| S14 | 4 | Financial fragility — Minsky FII, rate stress test, sectoral contagion, endogenous-money Minsky |
| S15 | 4 | Investment & accumulation — total investment, goodwill, self-financing, lease-adjusted leverage |
| S16 | 3 | Market structure — monopsony power, profit persistence, markup cyclicality |
| S17 | 4 | Banking data — FFIEC Call Reports (deep + bulk), BIS/OECD benchmarks, FDIC-CIK crosswalk |
| S18 | 4 | Macro mapping — panel-to-GDP coverage, Fed Z.1 flow of funds, BEA fixed assets, NIPA reference series |
| S19 | 6 | Econometrics I — Arellano-Bond GMM, buyback IV, structural VAR, competing risks, quantile regression, regime switching |
| S20 | 5 | Classical & Marxian theory — Kalecki profit equation, Goodwin cycles, prices of production, rate of exploitation, regulating capital |
| S21 | 1 | Ownership — Azar/Schmalz common-ownership test |
| S22 | 2 | Industry panel — SIC 4-digit panel and industry-level concentration |
| S23 | 3 | Production function — Levinsohn-Petrin TFP, TFP vs market power, firm age lifecycle |
| S24 | 3 | Earnings & efficiency — Beneish M-score, debt maturity/rollover risk, stochastic frontier |
| S25 | 3 | Shocks & cycles — China shock, credit term structure, panel-derived recession dating |
| S26 | 3 | Causal designs — TCJA difference-in-differences, zombie-threshold RD, Bartik shift-share |
| S27 | 1 | Networks — Diebold-Yilmaz spillover network |
| S28 | 4 | Distributional methods — distribution dynamics, conditional quantile treatment effects, finite mixture, copula tail dependence |
| S29 | 4 | Political economy — lobbying proxy, antitrust enforcement, union density, political connections |
| S30 | 4 | Econometrics II — correlated random effects, panel threshold, Bayesian VAR, wild cluster bootstrap |
| S31 | 5 | Macro structure — I-O linkages, gross-output TFP, secular stagnation, demand regime, marginal profit rate |
| S32 | 6 | **README** · Investment styles — style signatures, prevalence, forward returns, regimes, overlap, transitions |
| S33 | 6 | **README** · Firm lifecycle — Dickinson stages, RE/TE bins, composite lifecycle, durations, returns |
| S34 | 11 | **README** · Industry archetypes — trajectory clustering and per-industry atlases (energy, tech, pharma, consumer) |
| S35 | 4 | **README** · Applications — firm biographies, style-migration network, archetype report cards, style backtest |

`Technical/AnuData/project_registry.json` describes S01-S05 only and is a stale artifact of
early development; this table is the authoritative list. `export_outputs.py` likewise only
knows about studies up to S17, so outputs from S18-S35 are not collected by it — run those
studies' scripts directly and read their local `data/` directories.

## Build chain

There is **no orchestrator script**: run the steps in the order below. Everything after
`S01` depends on the panel `S01` produces.

### Step 1 — build the base panel (`graham_base.parquet`)

Two S01 scripts can produce `graham_base.parquet`. **`L01_load_xbrl.py` is the canonical
builder** and is the one the rest of the chain assumes:

```
python Technical/AnuData/S01/L01_load_xbrl.py     # canonical
```

`L01_build_xbrl_db.py` is an **optional alternative**: a full DuckDB ingest of every XBRL
fact (~294M rows, 15-20 minutes, 2-4 GB of disk) that also materializes a compatible
`annual_panel`. Use it if you want the complete fact-level database to query; it is not
required for any downstream study.

### Step 2 — add prices and macro context

```
python Technical/AnuData/S01/L01b_fetch_prices.py     # yfinance annual closes
python Technical/AnuData/S01/L01c_fred_context.py     # FRED macro series (needs FRED_API_KEY)
python Technical/AnuData/S01/L01d_enhance_panel.py    # derived columns; rewrites graham_base.parquet
```

### Step 3 — build the cleaned panel (`graham_base_clean.parquet`)

**This is the artifact most of the repository actually reads** — 56 tracked files load
`graham_base_clean.parquet`, not `graham_base.parquet`. `L01e` creates it; each subsequent
`L01*` step enriches it **in place**, so run them in alphabetical order:

```
python Technical/AnuData/S01/L01e_fix_outliers.py         # creates graham_base_clean.parquet
python Technical/AnuData/S01/L01f_enrich_tickers.py       # CIK-ticker fill (needs SEC_USER_AGENT)
python Technical/AnuData/S01/L01g_financial_va.py         # value added for financial firms (BEA T11200)
python Technical/AnuData/S01/L01h_perpetual_inventory.py  # firm-level capital stock
python Technical/AnuData/S01/L01i_backfill_deep.py        # pre-2008 backfill
python Technical/AnuData/S01/L01j_add_sic_codes.py        # 4-digit SIC codes
python Technical/AnuData/S01/L01k_compustat_crosswalk.py  # SEC Frames gap fill
python Technical/AnuData/S01/L01l_cusip_crosswalk.py      # CUSIP-CIK crosswalk
```

### Step 4 — validate, then run the studies

```
python Technical/AnuData/S01/V01_validate_panel.py    # coverage + integrity report
```

With the cleaned panel in place, the analysis studies are largely independent of each other
and can be run in any order — with two ordering rules:

- **`S06` runs last** among the core studies: its figure scripts plot CSVs written by
  `S02`-`S05` and `S10`.
- A few studies read another study's output rather than the panel — e.g. `S14/H11` reads
  `S14/H08`'s FII output and `S17`'s bank panel; `S34`/`S35` read `S32`/`S33`. Each script
  guards missing inputs, so a missing upstream file degrades that step rather than crashing
  the chain.

Optional acquisition steps in `S07` and `S17` add columns (patents, exec comp, 13F, employee
counts, FFIEC bank data) that specific later studies use; skip them and those studies skip
the corresponding analysis.

## Key Findings (first pass, 2026-05-10)

| Finding | Value | Implication |
|---------|-------|-------------|
| Profit rate dispersion widening | CV 0.58 to 1.19 (2000s to 2020s) | Challenges Shaikh equalization at firm level |
| Within-sector dominance | 96% of profit rate variance is within-sector | Firm heterogeneity, not sectoral divergence |
| TCJA tax cut | ETR 25.4% to 17.8% (-30%) | Largest structural break in panel |
| Buyback/capex ratio | 13% to 73% (2005 to 2020s) | Buybacks dominate corporate cash use |
| Investment drought | Replacement ratio 1.35 to 1.01 | Net investment near zero |
| Zombie firms | 53.5% can't cover interest (2020s) | 57% are chronic (>50% of years) |
| Financial Services CR4 | 0.65 to 0.94 | Extreme concentration |
| Net firm exit | -919/yr (2020s) | More firms leaving than entering |
| Firm size Gini | 0.94 | Extreme inequality among firms |
| Retained earnings erosion | 61.4% negative RE (2020s) | Up from 18.6% pre-GFC |
| Ponzi finance | 53.2% of firms (Minsky classification) | Leverage D/E rising from 0.44 to 1.35 |
| Superstar persistence | 37 firms in top-50 for 10+ years | But 49.9% 5-year overlap — partial churn |
| MEC below WACC | 66% of firms earn less than cost of capital (2024) | Keynesian investment drought quantified |
| MEC schedule shift | MEC > WACC: 74% (2008) → 34% (2024) | Demand curve for capital shifted left |
| Earnings obscurance | Technology CC=0.51 — 49% of earnings not backed by cash | Accrual-heavy sectors overstate profit |
| Growth capex collapse | Growth share of capex: ~85% (2008) → ~30% (2024) | Most capex is just maintenance |
| Profit quartile stickiness | Q1 (low profit) persistence: 77.7% | Unprofitable firms stay unprofitable |
| DuPont: leverage drives financials | Financial Services ROE from 7.76x leverage, not margins | Fragile profitability model |
| Altman Z: 65% in distress zone | Median Z-score = 0.59 (2024) | Most firms technically near bankruptcy |
| Survival by size | Q1 median = 7 years, Q4 = infinity | Small firms die fast |
| Profit rate convergence | β = 0.089 (91% mean reversion/year) | Strong support for Shaikh equalization |
| Investment drought is a transformation | Total inv (capex+R&D) rate rose 3.2%→3.6% | R&D compensates for falling capex |
| Minsky FII peaked 2023 | FII=0.77, 60% Ponzi firms, $43T Ponzi assets | Rate hikes pushed fragility to maximum |
| 9/13 sectors countercyclical markups | Prices rise in recessions | Strong evidence of market power |
| Labor share falling | 64.3% → 62.2% (-2pp, SGA-based) | Capital deepening / extraction |
| Info Tech: 25% goodwill | One quarter of assets from acquisitions | Growth via M&A, not organic |
| Financials most systemically connected | r=0.93 with Communication Services | Contagion risk concentrated in finance |
| Comm Services + Info Tech: monopsony signals | SGA/revenue falling + high CR4 | Wage suppression in concentrated sectors |
| SIC reclassification is 0% | Sectoral recomposition is genuine capital flow | Not an accounting artifact |
| US zombie share 3.5× Japan's | US 53.5% vs Japan 15% (2000s) | US zombification exceeds the original "zombie economy" |
| 6% of exits are acquisitions | 901 firms acquired, not killed | Reclassifying raises median survival 9→10 yr |
| Utilities highest acquisition rate | 29% of exits are M&A | Capital consolidation, not destruction |

## Scale

Measured from the tracked tree:

| | Count |
|---|---|
| Study directories | 34 (`S01`-`S08`, `S10`-`S35`) |
| Python scripts | 194 |
| Figure scripts (`S06`) | 14, plus a shared `style.py` |
| Panel | 128,274 firm-years · 15,041 companies · 94 columns · 1980-2026 (FY2026 partial) |
| Panel density | 13 of 80 columns above 90% coverage; dense from 2008 |

## Reproducibility and verification status

Be aware of what this repository does and does not let you check:

- **Essentially no test coverage, and no CI.** There is exactly one test — a smoke test that
  compiles every shipped script:

  ```
  python tests/test_scripts_compile.py     # or: pytest tests/
  ```

  It needs no data and no third-party packages, and it catches syntax errors and nothing
  else. No analysis in this repository has a correctness test, and nothing runs on push.
  The files with "test" in the name (`S14/H09_rate_stress_test.py`,
  `S35/G04_backtest_engine.py`) are subject-matter analyses, not software tests.
  `S01/V01_validate_panel.py` is a data-quality report on a built panel, not a test of the code.
- **No sample data.** The repository ships code only, so there is nothing to smoke-test
  against until you have assembled the data tree described in `data/MANIFEST.md`.
- **The Key Findings above have not been independently re-verified here.** They were produced
  by this code against the author's assembled data tree in May 2026. Rebuilding the panel from
  current SEC data will not reproduce them exactly: EDGAR company facts are restated over
  time, `yfinance` prices and FRED vintages move, and several inputs
  (`financial_metrics.csv`, the bank crosswalk) are themselves derived. Treat the numbers as
  the result of one run, documented so you can re-run it — not as a certified benchmark.

If you rebuild the panel, `V01_validate_panel.py` is the right first check: it reports row
counts, duplicate keys, referential integrity and per-column coverage, which is what you would
compare against the figures quoted in this README.
