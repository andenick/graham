# S33 — Lifecycle Classification

Maps every firm-year to a lifecycle stage using three frameworks: Dickinson (2011)
cash-flow signs, DeAngelo-DeAngelo-Stulz (2006) RE/TE bin, and a 7-tier composite.

## Pipeline

| Script | Output |
|--------|--------|
| `L01_dickinson_stage.py` | 5-stage Dickinson classification + 3-yr mode-smoothed. → `dickinson_stages.parquet` |
| `L02_re_te_bin.py` | Retained-earnings / total-equity bin. → `re_te_bins.parquet` |
| `L03_composite_lifecycle.py` | 7-tier composite (Dickinson + RE/TE + age). → `lifecycle_composite.parquet` |
| `A01_stage_distribution.py` | Stage shares over time and by sector. → `A01_stage_by_year.csv`, `_by_sector.csv` |
| `A02_stage_durations.py` | Median sojourn per stage; 1-yr Markov transitions. → `A02_stage_durations.csv`, `_transitions.csv` |
| `A03_stage_returns.py` | Forward 1/3/5-yr returns + accounting metrics by stage. → `A03_stage_returns.csv` |

## Key findings

- **Mature_payer share** rose from 0% in 1995 to 10.6% in 2024 (panel aging).
- **Decline share** rose from 0% to 14.9% — corporate decline is now a structural state, not transient.
- **Forward returns by stage (5yr ann.)**: mature_payer +9.06%, decline -6.74%, startup -10.71%. Clean monotonic ordering.
- **Median spell length**: mature_payer 3yr (sticky); decline only 2yr (firms either recover or exit fast).
- **established → mature_payer** at 16.8% per year — main graduation path.

## Caveats

- "Startup" composite tier is over-broad (every firm's first 3 years regardless of financials).
- Apple appears as "zombie_walking" in 2023+ because its retained earnings turned negative — buyback artifact, not actual zombie. Composite logic should be refined for buyback-heavy firms.
