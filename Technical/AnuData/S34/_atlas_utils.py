"""
Shared utilities for S34 atlas scripts.

Each atlas plots, for a given industry group, the median time-series of key
metrics by archetype (revenue growth, capex/sales, operating margin, ROIC, etc.)
and outputs both a CSV summary and a multi-panel figure.
"""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os
DATA_ROOT = Path(os.environ.get("DATA_ROOT", "data"))

DATA_DIR = Path(__file__).parent / "data"
FIG_DIR = Path(__file__).parent / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
PANEL_PATH = DATA_ROOT / "graham_base.parquet"


def load_industry_panel(industry_group: str) -> pd.DataFrame:
    """Return long firm-year panel restricted to one industry group, with
    archetype label attached and key derived metrics computed."""
    archetypes = pd.read_parquet(DATA_DIR / "industry_archetypes.parquet")
    archetypes = archetypes[archetypes.industry_group == industry_group]
    archetypes["cik"] = archetypes["cik"].astype(str)
    if archetypes.empty:
        raise ValueError(f"No archetypes for industry {industry_group}")

    panel = pd.read_parquet(PANEL_PATH)
    panel["cik"] = panel["cik"].astype(str)
    panel = panel[panel.cik.isin(archetypes.cik)]
    panel = panel.merge(archetypes[["cik", "archetype_id", "archetype_label"]],
                        on="cik", how="left")

    # Derived metrics
    panel["capex_to_sales"] = panel["capital_expenditures"].abs() / panel["revenue"].where(panel["revenue"] > 0)
    panel["rd_to_sales"] = panel["rd_expense"].fillna(0) / panel["revenue"].where(panel["revenue"] > 0)
    panel = panel.sort_values(["cik", "fiscal_year"])
    panel["revenue_growth_yoy"] = panel.groupby("cik")["revenue"].pct_change()
    panel["fcf_margin"] = panel["free_cash_flow"] / panel["revenue"].where(panel["revenue"] > 0)
    panel["debt_to_assets"] = panel["long_term_debt"].fillna(0) / panel["total_assets"].where(panel["total_assets"] > 0)

    return panel


def archetype_time_series(panel: pd.DataFrame, metrics: list, min_year: int = 1990) -> pd.DataFrame:
    """Per archetype, per year, median of each metric."""
    p = panel[panel.fiscal_year >= min_year]
    out = (p.groupby(["archetype_label", "fiscal_year"])[metrics]
           .median().reset_index())
    return out


def plot_atlas(ts: pd.DataFrame, metrics: list, title: str, outpath: Path):
    fig, axes = plt.subplots(len(metrics), 1, figsize=(12, 2.4 * len(metrics)),
                             sharex=True)
    if len(metrics) == 1:
        axes = [axes]
    archs = sorted(ts.archetype_label.unique())
    for ax, m in zip(axes, metrics):
        for arch in archs:
            sub = ts[ts.archetype_label == arch]
            ax.plot(sub.fiscal_year, sub[m], label=arch, alpha=0.85, linewidth=1.5)
        ax.set_ylabel(m, fontsize=9)
        ax.grid(True, alpha=0.3)
        ax.axhline(0, color="black", linewidth=0.5, alpha=0.5)
    axes[0].set_title(title, fontsize=12)
    axes[-1].set_xlabel("Fiscal Year")
    axes[0].legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8, ncol=1)
    plt.tight_layout()
    plt.savefig(outpath, dpi=120, bbox_inches="tight")
    plt.close()


def archetype_summary(panel: pd.DataFrame) -> pd.DataFrame:
    """Aggregate firm-level summary per archetype (medians + N firms)."""
    g = panel.groupby("archetype_label")
    summary = pd.DataFrame({
        "n_firms": panel.drop_duplicates("cik").groupby("archetype_label").size(),
        "n_firm_years": g.size(),
        "median_revenue_mn": (g["revenue"].median() / 1e6),
        "median_roa": g["roa"].median(),
        "median_op_margin": g["operating_margin"].median(),
        "median_capex_to_sales": g["capex_to_sales"].median(),
        "median_rd_to_sales": g["rd_to_sales"].median(),
        "median_debt_to_assets": g["debt_to_assets"].median(),
        "median_fcf_margin": g["fcf_margin"].median(),
        "median_revenue_growth_yoy": g["revenue_growth_yoy"].median(),
    }).reset_index()
    return summary


def run_atlas(industry_group: str, label: str = None):
    label = label or industry_group.lower().replace(" ", "_")
    panel = load_industry_panel(industry_group)

    metrics = ["revenue_growth_yoy", "operating_margin", "capex_to_sales",
               "rd_to_sales", "fcf_margin", "debt_to_assets"]

    ts = archetype_time_series(panel, metrics)
    summary = archetype_summary(panel)

    ts.to_csv(DATA_DIR / f"A_{label}_archetype_timeseries.csv", index=False)
    summary.to_csv(DATA_DIR / f"A_{label}_archetype_summary.csv", index=False)

    plot_atlas(ts, metrics, f"{industry_group} archetype trajectories",
               FIG_DIR / f"A_{label}_atlas.png")

    print(f"[atlas:{label}] {len(panel):,} firm-years, {summary['n_firms'].sum():,} firms")
    print(summary.to_string(index=False))
