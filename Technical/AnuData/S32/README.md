# S32 — Investment Style Taxonomy

Classifies every firm-year in the Graham panel against ~24 named investment styles
(value, quality, growth, factor, structural). Multi-label: a firm-year can carry
multiple style tags simultaneously (e.g., compounder + asset_light + mature).

## Pipeline

| Script | Output |
|--------|--------|
| `L02_style_definitions.yaml` | Single source of truth for style thresholds. Edit here to recalibrate. |
| `L01_style_signatures.py` | Computes derived metrics + binary flags per firm-year. → `data/firm_year_styles.parquet` (119,919 rows × 85 cols) |
| `A01_style_prevalence.py` | Population of each style by year. → `A01_style_prevalence.csv`, `_wide.csv` |
| `A02_style_forward_returns.py` | EW + cap-weighted 1/3/5-yr forward returns by style. → `A02_style_forward_returns.csv` |
| `A03_style_regime_conditional.py` | Returns conditional on (rates, inflation, cycle) regimes. → `A03_style_x_regime.csv` |
| `A04_style_overlap_matrix.py` | Pairwise Jaccard overlap. → `A04_style_overlap_jaccard.csv`, `_pairs.csv` |
| `A05_style_transitions.py` | 5-year style transition probabilities. → `A05_style_transitions.csv` |

## Key findings (panel-wide)

- **Compounders** (strict 5-criterion definition): 485 firm-years (0.40%) — rare. 13.25% persistence at 5-year lag.
- **Hyper-growth → zombie** in 5yrs: 14.5%. Most cash-burners flame out.
- **Cigar butt ↔ net-net** Jaccard 0.61 — sanity check passes.
- **Asset-light ↔ spawner** lift 65× — Pabrai's "spawner" concept maps strongly onto asset-light platforms.
- **Forward 5yr (annualized, equal-weight)**: net-net 14.5%, cigar_butt 12.6%, classic_value 11.9% lead. (Survivorship-biased.)

## Notes

- **Survivorship bias**: forward returns drop firms that exit the panel. CRSP delisting returns would correct this; we lack them.
- **Winsorization**: returns capped at [-95%, +300%] annualized to handle unadjusted splits / penny-stock pumps in yfinance close prices.
- **Sector normalization**: panel has dupe sectors (Technology vs Information Technology, etc.) — collapsed in `L02_style_definitions.yaml::sector_normalization`.
