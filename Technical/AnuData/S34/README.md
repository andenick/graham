# S34 — Industry Trajectory Atlas

Clusters firms within each industry into archetypal trajectory patterns based on
30 trajectory features (level, slope, vol of 10 financial metrics over each
firm's lifetime). KMeans (K=6) on quantile-transformed features.

## Pipeline

| Script | Output |
|--------|--------|
| `L01_trajectory_features.py` | 30-dim trajectory vector per firm (mean/slope/cv of 10 metrics). → `trajectory_features.parquet` (6,550 firms with ≥8 yrs of data) |
| `L02_industry_partition.py` | Industry group assignment. → `industry_groups.csv` |
| `M01_trajectory_clustering.py` | KMeans on quantile-transformed features within each industry. → `industry_archetypes.parquet`, `cluster_centroids.csv` |
| `M02_archetype_naming.py` | Auto-name archetypes from dominant z-scored features. → `archetype_names.csv`, `archetype_dictionary.md` |
| `A01_energy_atlas.py` | Energy sector archetype trajectories. → CSV + figure |
| `A02_tech_atlas.py` | Technology archetype trajectories. → CSV + figure |
| `A03_pharma_atlas.py` | Healthcare/pharma archetype trajectories. → CSV + figure |
| `A04_consumer_atlas.py` | Consumer Discretionary archetype trajectories. → CSV + figure |
| `A05_archetype_survival.py` | Median lifespan + 5/10-yr survival per archetype. → `A05_archetype_survival.csv` |
| `A06_archetype_returns.py` | Forward 1/3/5-yr returns per archetype. → `A06_archetype_returns.csv` |

## Key findings

- **Energy**: 6 archetypes ranging from unprofitable wildcatters (op margin -109%, capex 372%) to mature midstream toll-collectors (capex 8%, leverage 21%).
- **Tech**: arch4 (mature platform: ROA 4.6%, op margin 8.8%, leverage 8%) earns 13% 5-yr returns. Best in industry.
- **Pharma**: arch1 (cash-cow big pharma, leverage 16%) earns positive returns. Clinical-stage biotechs (arch0/3/5) lose 25%+ annualized.
- **Top archetypes by return**: Utilities_arch3 (15.6% ann. 5yr), Materials_arch3 (14.2%), Technology_arch4 (13.0%).
- **Worst archetypes**: Healthcare_arch0 (-25.8% — clinical-stage biotech burn), Healthcare_arch5 (-24.7%).

## Method choice

KMeans + QuantileTransformer chosen over HMM/DTW for speed and reproducibility.
QuantileTransformer is critical — without it, a few outlier firms create
degenerate clusters (one massive bucket + 5 singletons). The trade-off is loss
of interpretability of the standardized feature scale; centroids are reported
back in original units via inverse_transform.

## Bias notes

- Universe restricted to firms with ≥8 yrs of data → survivorship bias (5-yr
  survival rates trivially 100% by construction).
- Industry partition uses sector (top-down) not SIC 4-digit (bottom-up). Could
  refine using `industry` column if needed.
