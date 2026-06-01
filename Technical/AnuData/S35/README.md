# S35 — Synthesis & Front-End

User-facing deliverables that combine S32 styles, S33 lifecycle, and S34
trajectory archetypes.

## Pipeline

| Script | Purpose |
|--------|---------|
| `G01_firm_biography.py <TICKER>` | Year-by-year card with style tags, lifecycle stage, archetype, and key financials for any ticker. → `data/biographies/{TICKER}.md` |
| `G02_style_migration_sankey.py` | Migration of firms between dominant styles across decades. → `data/G02_style_migrations.csv`, `figures/G02_sankey_*.png` |
| `G03_archetype_report_cards.py` | Per-industry markdown card showing all archetypes, lifespan, returns, sample firms. → `data/report_cards/*.md` |
| `G04_backtest_engine.py` | Annual-rebalance EW portfolio per style, cumulative return + summary metrics. → `data/G04_portfolio_*.csv`, `figures/G04_cumulative_returns.png` |

## Backtest results (1995-2024, equal-weight, annual rebalance)

| Style | CAGR | Excess | Sharpe | Max DD |
|-------|------|--------|--------|--------|
| distressed | 22.0% | +12.9% | 0.71 | -15.8% |
| classic_value | 18.5% | +10.1% | 1.13 | -6.7% |
| net_net | 14.8% | +7.8% | 0.74 | -26.3% |
| size_small | 14.4% | +7.1% | 0.78 | -19.8% |
| cigar_butt | 13.3% | +6.5% | 0.62 | -28.5% |
| magic_formula | 12.9% | +5.0% | 0.81 | -10.9% |
| asset_light | 12.7% | +4.8% | 0.87 | -18.1% |
| capital_cycle_play | 11.8% | +3.8% | 0.87 | -14.5% |
| growth | 11.6% | +4.3% | 0.69 | -23.0% |
| dividend_aristocrat | 10.3% | +1.7% | 0.86 | -8.6% |

Survivorship-biased; treat as relative ranking, not absolute predictor of future returns.

## Sample biography (Apple Inc, AAPL)

The biography traces Apple from "established" → "mature_payer" → "asset_light" → "spawner",
with magic_formula tags 2014-2018, momentum 2019, and asset_light from 2021 onward.
The "zombie_walking" lifecycle tag from 2023 is a known false positive — Apple's
retained earnings went negative due to aggressive buybacks (not operational distress).

## Decade-level migration (2010s → 2020s, top flows)

- capital_cycle_play → capital_cycle_play (289 firms — sticky)
- quality_factor → quality_factor (222)
- asset_heavy → asset_heavy (216)
- size_small → size_small (207)
- dividend_aristocrat → dividend_aristocrat (179)
- quality_factor → zombie (129) — quality erosion path

## Usage

```bash
# Lookup any firm
python G01_firm_biography.py MSFT
python G01_firm_biography.py BRK.B

# Regenerate everything
python G02_style_migration_sankey.py
python G03_archetype_report_cards.py
python G04_backtest_engine.py
```
